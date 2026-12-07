"""TarsLMDecoderLayer 的单元测试。"""

import pytest
import torch

from model.decoder_layer import TarsLMDecoderLayer
from model.ffn import TarsLMFeedForward
from tests.utils import RefDecoderLayer, assert_tensors_allclose


@pytest.fixture
def layer(layer_config):
    """创建标准 DecoderLayer"""
    return TarsLMDecoderLayer(layer_config)


class TestShape:
    """形状校验"""

    def test_output(self, layer):
        """输出形状与输入一致"""
        out, kv = layer(torch.randn(2, 16, 64))
        assert out.shape == (2, 16, 64) and kv is None

    def test_kv_cache(self, layer):
        """use_cache=True 返回每层 KV"""
        _, kv = layer(torch.randn(2, 16, 64), use_cache=True)
        assert kv is not None and kv[0].shape == (2, 4, 16, 16)


class TestNumerical:
    """数值一致性"""

    def test_vs_reference(self, layer, layer_config):
        """对照独立组装参考 DecoderLayer"""
        ref = RefDecoderLayer(layer_config)
        ref.load_state_dict(layer.state_dict())
        ref.eval()
        layer.eval()
        x = torch.randn(2, 8, 64)
        a, _ = layer(x)
        e, _ = ref(x)
        assert_tensors_allclose(a, e, rtol=1e-4)

    def test_pre_norm_order(self, layer):
        """两个 Norm 置零后残差使 output==input (证明 Pre-Norm 顺序正确)"""
        layer.eval()
        with torch.no_grad():
            layer.input_layernorm.weight.zero_()
            layer.post_attention_layernorm.weight.zero_()
        x = torch.randn(2, 4, 64)
        out, _ = layer(x)
        assert_tensors_allclose(out, x, rtol=1e-3)


class TestNoDropout:
    """DecoderLayer 不含任何 dropout 模块（预训练阶段业界一律关闭）。"""

    def test_no_dropout_modules(self, layer):
        """层内不应存在 nn.Dropout 子模块"""
        from torch import nn
        assert not any(isinstance(m, nn.Dropout) for m in layer.modules()), (
            "DecoderLayer 不应包含 Dropout 模块"
        )

    def test_mlp_is_dense_swiglu(self, layer):
        """MLP 必须是稠密 SwiGLU"""
        assert isinstance(layer.mlp, TarsLMFeedForward)
