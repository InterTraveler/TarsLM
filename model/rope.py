"""RoPE 旋转位置编码实现。

包含核心旋转变换 _rotate_half 与预计算 cos/sin 频率表的
TarsLMRotaryEmbedding，用于在 Attention 前对 query/key 施加相对位置信息。
"""

import torch
from torch import nn


def _rotate_half(x, cos, sin):
    """RoPE 核心旋转变换 —— 复数旋转公式的实部/虚部分解。

    将输入 x 沿最后一维对半拆分为 (x1, x2)，按 e^(i*theta) 复数旋转展开：
        real = x1 * cos - x2 * sin    （实部）
        imag = x2 * cos + x1 * sin    （虚部）

    参数:
        x:   待旋转的张量, shape (..., head_dim)
        cos: 预计算的 cos(theta), shape (..., head_dim//2)
        sin: 预计算的 sin(theta), shape (..., head_dim//2）
    返回:
        旋转后的张量, shape 同 x
    """
    d2 = x.shape[-1] // 2                # 对半拆分点: head_dim / 2
    x1, x2 = x[..., :d2], x[..., d2:]    # 将最后一维拆成前后两半
    return torch.cat([
        x1 * cos - x2 * sin,             # 实部: 前半按旋转矩阵变换
        x2 * cos + x1 * sin,             # 虚部: 后半按旋转矩阵变换
    ], dim=-1)                            # 沿最后一维拼接回去


class TarsLMRotaryEmbedding(nn.Module):
    """旋转位置编码器：在 __init__ 中预计算 cos/sin 频率表, forward 时直接切片查表。

    频率公式: theta_i = base^(-2i/dim), i = 0, 1, ..., dim/2-1
    base 越大越能支持长序列外推（Llama 默认 10000, Llama 3 用 500000）

    预计算的 cos/sin 注册为 buffer:
    - persistent=False: 不保存到 state_dict（forward 时可重新计算，省磁盘）
    - requires_grad=False: buffer 默认不参与梯度更新

    from_pretrained 之后 buffer 里的 cos/sin 不能直接用：transformers 加载模型时
    会把每个非持久 buffer 换成 torch.empty_like，也就是未初始化内存。它只给官方
    那套带 original_inv_freq 的 RoPE 模块重建频率表，本模块不满足那个约定，
    频率表就成了随机垃圾，注意力分数随之爆炸，表现为 loss 或梯度 NaN、
    梯度范数涨到 1e7 量级。

    频率只由 (dim, base) 现算，不依赖任何已存在的张量；首次前向时校验缓存的表，
    失效就重建一次。
    """

    def __init__(self, dim, max_seq_len=2048, base=10000.0):
        super().__init__()

        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # ---- 预计算的 cos/sin 注册为 buffer（不参与梯度、不写入 checkpoint）----
        self.register_buffer("cos", torch.empty(0), persistent=False)
        self.register_buffer("sin", torch.empty(0), persistent=False)

        # 频率表是否已经校验过（首次前向时校验一次，失效则重建）
        self._table_checked = False

        # 直接建模型时立刻把频率表算好；from_pretrained 走的是 meta 设备
        # 初始化流程，那阶段拿不到真实张量，交给首次前向补算（见 forward）。
        angles = self._angles()
        if not angles.is_meta:
            self._fill_table(angles)

    def _angles(self) -> torch.Tensor:
        """按 (dim, base) 算出所有位置的旋转角度。

        频率沿维度指数衰减，低频（i 小）对应长距离依赖。
        """
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32) / self.dim)
        )
        return torch.outer(torch.arange(self.max_seq_len, dtype=torch.float32), inv_freq)

    def _fill_table(self, angles: torch.Tensor) -> None:
        """用给定的角度填充 cos/sin 频率表。"""
        self.cos = torch.cos(angles)
        self.sin = torch.sin(angles)

    def _table_is_valid(self) -> bool:
        """校验缓存的频率表是否还能用。

        判据：形状正确、取值全为有限数、落在 [-1, 1] 内、位置 0 满足
        cos=1 / sin=0。最后一条用来挡住整块内存恰好全是 0 的情况 ——
        形状和值域都过得去，内容却是垃圾。
        """
        if self.cos.shape != (self.max_seq_len, self.dim // 2):
            return False
        if self.sin.shape != self.cos.shape:
            return False
        if not bool(torch.isfinite(self.cos).all()) or not bool(torch.isfinite(self.sin).all()):
            return False
        if float(self.cos.abs().max()) > 1.0 + 1e-6:
            return False
        if float(self.sin.abs().max()) > 1.0 + 1e-6:
            return False
        return (
            abs(float(self.cos[0, 0]) - 1.0) < 1e-6
            and abs(float(self.sin[0, 0])) < 1e-6
        )

    def forward(self, xq, xk, position_ids=None):
        """对 query 和 key 施加旋转位置编码。

        注意: 不对 value 施加 RoPE！RoPE 的设计原则是位置信息只影响
        "谁关注谁"（Attention Score），不影响"关注的内容"（Attention Output）。

       参数:
            xq: query 张量, shape (batch, num_heads, seq_len, head_dim)
            xk: key   张量, shape (batch, num_heads, seq_len, head_dim)
            position_ids: 可选绝对位置索引，shape (batch, seq_len)
        返回:
            (旋转后的 query, 旋转后的 key)
        """
        # 首次前向校验频率表；被 from_pretrained 污染过就按 (dim, base) 重建。
        if not self._table_checked:
            self._table_checked = True
            if not self._table_is_valid():
                self._fill_table(self._angles().to(xq.device))
        elif self.cos.device != xq.device:
            self._fill_table(self._angles().to(xq.device))

        batch_size, _, seq_len, _ = xq.shape
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=xq.device, dtype=torch.long)
        else:
            position_ids = position_ids.to(xq.device, dtype=torch.long)

        if position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        elif position_ids.shape[0] == 1 and batch_size != 1:
            position_ids = position_ids.expand(batch_size, -1)

        # 位置索引在 batch 维展开，head 维插入 1 以适配 Q/K 的四维形状。
        # cos/sin 以 float32 buffer 保存，但必须跟随输入 dtype，否则 fp16/bf16
        # 训练时 q/k 会被提升为 float32，破坏混合精度并增加显存占用。
        cos = self.cos[position_ids].unsqueeze(1).to(dtype=xq.dtype)
        sin = self.sin[position_ids].unsqueeze(1).to(dtype=xq.dtype)
        return _rotate_half(xq, cos, sin), _rotate_half(xk, cos, sin)
