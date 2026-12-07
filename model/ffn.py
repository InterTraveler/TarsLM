"""TarsLM 前馈网络实现。

只包含标准 SwiGLU 稠密前馈网络 TarsLMFeedForward。
"""

import torch.nn.functional as F
from torch import nn


class TarsLMFeedForward(nn.Module):
    """SwiGLU 前馈网络: 用门控机制控制信息流动。

    SwiGLU 公式: FFN(x) = down( SiLU(gate(x)) * up(x) )
      - gate(x): 门控信号，经过 SiLU 激活后决定"哪些信息可以通过"
      - up(x):   升维后的特征表示（hidden → intermediate）
      - SiLU(gate) * up: 逐元素乘法（Hadamard Product），门控信号 × 特征
      - down(x): 降维回 hidden_size（intermediate → hidden）

    为什么用 SwiGLU 而不是传统 ReLU FFN？
    SwiGLU 的门控机制让网络能自适应地选择信息，在多项基准中优于 ReLU。
    三个线性投影全部无 bias —— 与 Llama / Qwen / Gemma 系列保持一致。
    """

    def __init__(self, config):
        super().__init__()

        # ---- 三个线性投影层 ----
        # gate_proj: hidden → intermediate（门控信号，决定哪些信息通过）
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        # up_proj:   hidden → intermediate（升维投影，把 hidden 映射到更大的空间）
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        # down_proj: intermediate → hidden（降维投影，把增强后的表示压回 hidden_size）
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        """前向传播 —— 仅一行, 但包含了完整的门控+升维+降维流程。

        参数:
            x: 输入, shape (batch, seq, hidden_size)
        返回:
            输出, shape (batch, seq, hidden_size)
        """
        # F.silu = SiLU（Sigmoid Linear Unit）= x * sigmoid(x)，比 ReLU 更平滑
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
