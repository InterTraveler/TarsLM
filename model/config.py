"""TarsLM 模型配置。

定义 vocab_size、hidden_size、num_layers 等全部架构超参，
继承 Hugging Face PretrainedConfig 以兼容 AutoModel 等生态接口。

架构口径与 Llama 3 系列保持一致：Pre-Norm RMSNorm + RoPE + SwiGLU +
GQA + 无 bias + tied embedding，不提供 dropout（预训练阶段业界一律关闭）。
"""

from transformers import PretrainedConfig


class TarsLMConfig(PretrainedConfig):
    # model_type 用于 AutoModel 自动识别并加载本配置类
    model_type = "tarslm"

    def __init__(
            self,
            vocab_size: int = 32000,              # 词表大小，需与分词器实际词表一致
            hidden_size: int = 768,               # Transformer 隐藏层维度
            num_layers: int = 16,                 # Decoder 层数（depth）
            num_attention_heads: int = 16,        # 多头注意力头数（MHA）
            num_key_value_heads: int = 16,        # KV 头数（GQA 支持；等于 num_attention_heads 时为 MHA）
            intermediate_size: int = 2688,        # FFN / SwiGLU 中间层维度（Llama 3 口径 ≈ 3.5× hidden）
            max_seq_len: int = 4096,              # 模型支持的最大序列长度（位置编码预计算上限）
            norm_eps: float = 1e-6,               # RMSNorm 的 epsilon，防除零
            rope_theta: float = 500000.0,         # RoPE 旋转基频（越大支持越长外推）
            initializer_range: float = 0.02,      # 权重初始化标准差（对齐 Llama）
            tie_word_embeddings: bool = True,     # 是否共享输入嵌入层和 lm_head 权重
            z_loss_weight: float = 0.0,           # z-loss 权重（0 = 关闭），约束 logits 幅度
            pad_token_id: int = 0,                # 填充 token ID，训练时以 tokenizer 实际值为准
            bos_token_id: int = 1,                # 句首 token ID，训练时以 tokenizer 实际值为准
            eos_token_id: int = 2,                # 句尾 token ID，训练时以 tokenizer 实际值为准
            **kwargs,
    ):
        # 早期校验，避免后续 reshape/索引阶段才暴露难懂错误。
        if vocab_size <= 0:
            raise ValueError("vocab_size 必须大于 0")
        if hidden_size <= 0 or num_layers <= 0 or intermediate_size <= 0:
            raise ValueError("hidden_size、num_layers、intermediate_size 必须大于 0")
        if num_attention_heads <= 0 or num_key_value_heads <= 0:
            raise ValueError("注意力头数必须大于 0")
        if hidden_size % num_attention_heads != 0:
            raise ValueError("hidden_size 必须能被 num_attention_heads 整除")
        if (hidden_size // num_attention_heads) % 2 != 0:
            raise ValueError("每个注意力头的维度必须是偶数")
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError("num_attention_heads 必须能被 num_key_value_heads 整除")
        if max_seq_len <= 0:
            raise ValueError("max_seq_len 必须大于 0")
        if norm_eps <= 0 or rope_theta <= 0:
            raise ValueError("norm_eps 和 rope_theta 必须大于 0")
        if not 0 <= pad_token_id < vocab_size:
            raise ValueError("pad_token_id 必须在 [0, vocab_size) 范围内")
        if not 0 <= bos_token_id < vocab_size:
            raise ValueError("bos_token_id 必须在 [0, vocab_size) 范围内")
        if not 0 <= eos_token_id < vocab_size:
            raise ValueError("eos_token_id 必须在 [0, vocab_size) 范围内")

        # 父类的 __init__ 只声明 **kwargs，这里直接赋值，效果与传参一致
        super().__init__(**kwargs)
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.tie_word_embeddings = tie_word_embeddings
        # 以下将全部架构超参挂载到 self 上，供建模代码通过 config.xxx 访问
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_hidden_layers = num_layers  # HF 标准别名（generate / cache 需要）
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.max_seq_len = max_seq_len
        self.max_position_embeddings = max_seq_len
        self.norm_eps = norm_eps
        self.rope_theta = rope_theta
        self.initializer_range = initializer_range
        self.z_loss_weight = z_loss_weight
