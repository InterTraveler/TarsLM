"""SwiGLU 前馈网络 TarsLMFeedForward 的单元测试。"""

import pytest
import torch

from model.ffn import TarsLMFeedForward
from tests.utils import assert_tensors_allclose, ref_swiglu_ffn


@pytest.fixture
def ffn(ffn_config):
    """创建标准 SwiGLU FFN 模块"""
    return TarsLMFeedForward(ffn_config)


class TestShape:
    """形状校验: 输出等于输入"""

    def test_output(self, ffn):
        assert ffn(torch.randn(2, 16, 64)).shape == (2, 16, 64)


class TestNumerical:
    """数值一致性"""

    def test_vs_reference(self, ffn):
        """与独立 SwiGLU 公式参考对齐"""
        x = torch.randn(2, 8, 64)
        expected = ref_swiglu_ffn(x, ffn.gate_proj.weight, ffn.up_proj.weight, ffn.down_proj.weight)
        assert_tensors_allclose(ffn(x), expected)

    def test_zero_weights_zero_output(self, ffn):
        """所有权重置零时输出全零 (无 bias 泄漏)"""
        for p in ffn.parameters(): p.data.zero_()
        assert_tensors_allclose(ffn(torch.randn(2, 4, 64)), torch.zeros(2, 4, 64))

    def test_no_bias(self, ffn):
        """三个投影层都不带 bias —— 与 Llama / Qwen 系列一致"""
        assert ffn.gate_proj.bias is None
        assert ffn.up_proj.bias is None
        assert ffn.down_proj.bias is None


class TestGradient:
    """梯度稳定性"""

    def test_all_params_flow(self, ffn):
        """所有权重参数都有梯度"""
        ffn.train()
        x = torch.randn(2, 8, 64, requires_grad=True)
        ffn(x).pow(2).mean().backward()
        for name, p in ffn.named_parameters():
            assert p.grad is not None, f"{name} missing grad"
