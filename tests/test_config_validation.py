"""TarsLMConfig 架构参数校验测试。"""

import pytest

from model.config import TarsLMConfig


def test_valid_config_creates():
    config = TarsLMConfig(
        vocab_size=128,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    assert config.hidden_size == 64


def test_default_config_is_llama_style():
    """默认配置应与 Llama 3 缩小版口径一致。"""
    config = TarsLMConfig()
    assert config.vocab_size == 32000
    assert config.hidden_size == 768
    assert config.num_layers == 16
    assert config.intermediate_size == 2688
    assert config.rope_theta == 500000.0
    assert config.tie_word_embeddings is True
    assert config.z_loss_weight == 0.0


def test_removed_options_are_gone():
    """已砍掉的选项不应再出现在配置上（避免留下僵尸开关）。"""
    config = TarsLMConfig()
    for removed in (
        "use_moe",
        "num_experts",
        "moe_top_k",
        "moe_load_balance_weight",
        "moe_router_z_loss_weight",
        "attention_dropout",
        "hidden_dropout",
        "use_bias",
    ):
        assert not hasattr(config, removed), f"{removed} 应已从配置中移除"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"hidden_size": 63, "num_attention_heads": 4}, "hidden_size"),
        ({"hidden_size": 72, "num_attention_heads": 6, "num_key_value_heads": 4}, "num_key_value_heads"),
        ({"pad_token_id": 999, "vocab_size": 128}, "pad_token_id"),
        ({"rope_theta": 0}, "rope_theta"),
    ],
)
def test_invalid_config_raises(kwargs, message):
    base = {
        "vocab_size": 128,
        "hidden_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
    }
    base.update(kwargs)
    with pytest.raises(ValueError, match=message):
        TarsLMConfig(**base)
