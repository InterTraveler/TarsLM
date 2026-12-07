"""TarsLM Decoder-Only 语言模型的顶层组装。

将 Embedding、多层 DecoderLayer、RMSNorm 与 lm_head 组合为完整模型，
并继承 PreTrainedModel 与 GenerationMixin，兼容 Hugging Face 的
保存/加载与 generate() 生成接口。
"""

from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GenerationMixin, PreTrainedModel
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast

from model.config import TarsLMConfig
from model.decoder_layer import TarsLMDecoderLayer
from model.norm import TarsLMRMSNorm

# =========================================================================
#  TarsLM 主模型（组装所有模块）
# =========================================================================
# 这是最顶层，把所有子模块组装成一个完整的 Decoder-Only 语言模型。
#
# 数据流（从输入到输出）：
#   input_ids (token 索引)
#       |
#   Embedding（把整数 token ID 映射为稠密向量）
#       |
#   [DecoderLayer x N]（N 层 Transformer，逐层处理）
#       |
#   RMSNorm（最终归一化）
#       |
#   lm_head（线性投影 hidden -> vocab_size，得到每个 token 的"得分"）
#       |
#   logits (batch, seq_len, vocab_size)
#
# 继承关系说明：
#   - PreTrainedModel：HuggingFace 基类，提供 save_pretrained / from_pretrained 等通用能力
#   - GenerationMixin：提供 model.generate() 方法，支持贪心解码、采样、beam search 等生成策略

class TarsLMModel(PreTrainedModel, GenerationMixin):
    """TarsLM Decoder-Only 语言模型。

    调用方式：
        from model.config import TarsLMConfig
        from model.model import TarsLMModel

        config = TarsLMConfig()          # 使用默认超参
        model = TarsLMModel(config)      # 实例化模型

        # 训练：输入 input_ids 和 labels，自动计算交叉熵损失
        loss = model(input_ids, labels=labels).loss

        # 推理：调用 generate() 逐 token 生成
        output_ids = model.generate(input_ids, max_new_tokens=100)
    """

    config_class = TarsLMConfig  # 文件内无显式引用, 由 PreTrainedModel 基类通过 type(self).config_class 访问, 用于 save/from_pretrained

    # transformers 用这个标记判断模型是否支持"激活检查点"。本模型逐层包装
    # torch.utils.checkpoint.checkpoint，支持检查点，因此置 True。
    supports_gradient_checkpointing = True

    # 本模型自己计算损失（shift 后按 micro-batch 取均值），不满足 HF 的
    # "损失已按 num_items_in_batch 归一化" 前提。transformers >= 5 会把带
    # **kwargs 的 forward 判定为接受 loss kwargs，从而跳过梯度累积的损失缩放，
    # 导致累积后的梯度被放大 N 倍、永远被梯度裁剪削平，学习率调度形同虚设。
    # 显式关掉后，Trainer 会像旧版一样把损失除以累积步数，语义才正确。
    # 参考 Gemma 3 的同款修复（transformers PR #37208）。
    accepts_loss_kwargs = False

    def __init__(self, config):
        """参数:
            config: TarsLMConfig 实例，包含所有架构超参
        """
        super().__init__(config)

        # ---- 1. 词嵌入层 ----
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size,
                                         padding_idx=config.pad_token_id)
        # ---- 2. Transformer 层堆叠 ----
        self.layers = nn.ModuleList([TarsLMDecoderLayer(config) for _ in range(config.num_layers)])
        # ---- 3. 最终归一化层 ----
        self.norm = TarsLMRMSNorm(config.hidden_size, config.norm_eps)
        # ---- 4. 语言模型头 ----
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # ---- 5. 权重绑定（Weight Tying）----
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # ---- 6. HF 标准后处理 ----
        self.post_init()
        if config.tie_word_embeddings:
            # post_init 遍历到 lm_head 时可能覆盖共享的 embedding，重新保证 pad token 为零。
            with torch.no_grad():
                self.embed_tokens.weight[config.pad_token_id].zero_()

    def _init_weights(self, module):
        """HuggingFace 标准权重初始化回调。"""
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx] = 0.0

    def count_parameters(self) -> tuple[int, str]:
        """统计模型参数量并返回人类可读的缩写形式。

        Returns:
            (total_params, size_str)：例如 (1_300_000, "1.30M")。
        """
        total_params = sum(p.numel() for p in self.parameters())
        if total_params >= 1e9:
            size_str = f"{total_params / 1e9:.2f}B"
        elif total_params >= 1e6:
            size_str = f"{total_params / 1e6:.2f}M"
        elif total_params >= 1e3:
            size_str = f"{total_params / 1e3:.1f}K"
        else:
            size_str = f"{total_params:,}"
        return total_params, size_str

    def get_input_embeddings(self):
        """返回输入嵌入层。"""
        return self.embed_tokens

    def set_input_embeddings(self, value):
        """替换输入嵌入层。"""
        self.embed_tokens = value

    def activation_checkpointing_enable(self, activation_checkpointing_kwargs=None,
                                        every_n_layers: int = 1, offload: bool = False):
        """开启激活检查点（transformers v5 改名后的标准入口）。

        本模型逐层包装 torch.utils.checkpoint.checkpoint，只实现了 every_n_layers，
        activation_checkpointing_kwargs 与 offload 暂不支持。
        """
        # pylint: disable=unused-argument
        step = max(1, int(every_n_layers))
        for index, layer in enumerate(self.layers):
            layer.gradient_checkpointing = index % step == 0

    def activation_checkpointing_disable(self):
        """关闭激活检查点。"""
        for layer in self.layers:
            layer.gradient_checkpointing = False

    # transformers v4 与早期 v5 仍调用旧接口，保留兼容
    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None,
                                      every_n_layers: int = 1, offload: bool = False):
        """旧接口，等价于 activation_checkpointing_enable。"""
        # pylint: disable=unused-argument
        self.activation_checkpointing_enable(every_n_layers=every_n_layers)

    def gradient_checkpointing_disable(self, **kwargs):
        """旧接口，等价于 activation_checkpointing_disable。"""
        # pylint: disable=unused-argument
        self.activation_checkpointing_disable()

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None,
                                      attention_mask=None, position_ids=None,
                                      cache_position=None, cache=None, **kwargs):
        """为增量推理准备输入。"""
        # v5 用 cache 传 KV 缓存，旧版用 past_key_values，这里统一成 cache
        if cache is None:
            cache = past_key_values
        # DynamicCache is truthy even when empty; check actual content
        if cache is not None:
            if hasattr(cache, "get_seq_length"):
                has_cache = cache.get_seq_length() > 0
            else:
                has_cache = len(cache) > 0  # legacy tuple
        else:
            has_cache = False
        if has_cache:
            input_ids = input_ids[:, -1:]  # 只取当前步
            if position_ids is not None and position_ids.shape[-1] > input_ids.shape[-1]:
                position_ids = position_ids[:, -input_ids.shape[-1]:]
            if attention_mask is not None and attention_mask.dim() == 4:
                # 2D mask 保留完整长度，Attention 内部会结合缓存长度构造 key mask；
                # 4D mask 只裁掉当前 query 对应的历史行。
                attention_mask = attention_mask[:, :, -input_ids.shape[1]:, :]

        if position_ids is None:
            if cache_position is not None:
                position_ids = cache_position.unsqueeze(0).expand(input_ids.shape[0], -1)
            else:
                past_length = 0
                if cache is not None:
                    if hasattr(cache, "get_seq_length"):
                        past_length = cache.get_seq_length()
                    elif len(cache) > 0 and cache[0][0] is not None:
                        past_length = cache[0][0].shape[-2]
                position_ids = past_length + torch.arange(
                    input_ids.shape[1], device=input_ids.device, dtype=torch.long
                )
                position_ids = position_ids.unsqueeze(0).expand(input_ids.shape[0], -1)

        return {'input_ids': input_ids, 'cache': cache,
                'attention_mask': attention_mask, 'position_ids': position_ids,
                'use_cache': True}

    def forward(self, input_ids=None, attention_mask=None, labels=None,
                past_key_values=None, use_cache=False, position_ids=None,
                cache=None, **kwargs):
        """前向传播。"""
        # v5 用 cache，旧版用 past_key_values
        if cache is None:
            cache = past_key_values
        # 兼容 HF >=4.45 的 DynamicCache 格式：取回每层的 (k, v)
        kv_layers = None
        if isinstance(cache, DynamicCache):
            if cache.layers:
                cache_layers = [cast(Any, layer) for layer in cache.layers]
                kv_layers = [
                    (layer.keys, layer.values)
                    for layer in cache_layers
                    if hasattr(layer, "keys") and hasattr(layer, "values")
                ]
        elif cache is not None:
            # 旧版的 list / tuple 形式
            kv_layers = list(cache)

        # ---- 第 1 步：Token 嵌入 ----
        hidden_states = self.embed_tokens(input_ids)

        # 如果开启了 KV 缓存，用列表收集每一层的 (k, v)
        new_kv_caches: list = []

        # ---- 第 2 步：逐层 Transformer ----
        for i, layer in enumerate(self.layers):
            past_kv = kv_layers[i] if (kv_layers is not None
                                       and i < len(kv_layers)) else None
            hidden_states, kv_cache = layer(
                hidden_states, attention_mask=attention_mask,
                past_key_value=past_kv, use_cache=use_cache,
                position_ids=position_ids,
            )
            if use_cache:
                new_kv_caches.append(kv_cache)

        # ---- 第 3 步：最终 Norm + lm_head ----
        logits = self.lm_head(self.norm(hidden_states))

        # ---- 第 4 步：计算损失（如果提供了 labels）----
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)),
                                   shift_labels.view(-1), ignore_index=-100,
                                   reduction='mean')
            # z-loss：约束 logits 的 logsumexp 幅度，避免个别 token 的 logits 过大导致
            # 训练不稳定（PaLM / OLMo 3 采用的做法）。仅在启用时计算。
            z_loss_weight = getattr(self.config, "z_loss_weight", 0.0)
            if z_loss_weight > 0:
                valid = shift_labels != -100
                if bool(valid.any()):
                    # 先在原生精度下做 logsumexp（内部以 fp32 累加），再提升到 fp32 计算平方，
                    # 避免对整个 logits 张量做一次 fp32 拷贝。
                    z = torch.logsumexp(shift_logits, dim=-1).float()[valid]
                    loss = loss + z_loss_weight * z.pow(2).mean()

        return CausalLMOutputWithPast(
            loss=loss, logits=logits,
            cache=tuple(new_kv_caches) if use_cache else None,  # pyright: ignore[reportCallIssue]
        )

    @property
    def _tied_weights_keys(self):
        """识别模型中的权重共享关系。"""
        if self.config.tie_word_embeddings:
            return {"lm_head.weight": "embed_tokens.weight"}
        return {}
