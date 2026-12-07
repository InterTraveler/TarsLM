"""训练配置辅助函数的单元测试。

本文件只验证配置字典的合并、路径解析以及 token 预算换算逻辑，不会创建
任何 TarsLMModel，因此可以在普通 CPU 环境下安全运行。
"""

from pathlib import Path

import pytest
import yaml

from common.training_utils import (
    apply_finetune_overrides,
    merge_pretrain_sections,
    resolve_config_paths,
    resolve_training_steps,
    validate_training_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "config"


def load_config(name: str) -> dict:
    """使用 UTF-8 读取项目 ``config`` 目录下的 YAML 配置。"""
    with open(CONFIG_DIR / name, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_only_two_configs_exist():
    """项目只保留冒烟测试与单卡正式训练两份配置。"""
    names = sorted(path.name for path in CONFIG_DIR.glob("*.yaml"))
    assert names == ["consumer.yaml", "default.yaml"]


def test_configs_have_no_moe_or_hardware_section():
    """MoE 与 hardware 段已移除，配置顶层只剩 model / pretrain / finetune。"""
    for name in ("default.yaml", "consumer.yaml"):
        cfg = load_config(name)
        assert "moe" not in cfg
        assert "hardware" not in cfg
        assert set(cfg) == {"model", "pretrain", "finetune"}


def test_merge_pretrain_sections():
    """pretrain 子段应被提升到顶层，并且不修改原始配置字典。"""
    cfg = {
        "model": {"hidden_size": 16},
        "pretrain": {
            "training": {"max_steps": 10},
            "dataset": {"data_format": "json"},
            "paths": {"checkpoint_dir": "./checkpoints/"},
        },
    }

    merged = merge_pretrain_sections(cfg)

    # 顶层字段可被入口脚本直接读取。
    assert merged["training"] == {"max_steps": 10}
    assert merged["dataset"]["data_format"] == "json"
    assert merged["paths"]["checkpoint_dir"] == "./checkpoints/"
    # 输入字典不应因为合并操作而被污染。
    assert "training" not in cfg


def test_finetune_overrides_merge_and_preserve_defaults():
    """finetune 只覆盖指定字段，其余字段继续继承 pretrain 默认值。"""
    cfg = {
        "pretrain": {
            "training": {
                "max_steps": 50000,
                "warmup_steps": 2000,
                "learning_rate": 3.0e-4,
            },
            "dataset": {
                "data_format": "jsonl",
                "train_data_path": "/data/pretrain/",
            },
            "paths": {"checkpoint_dir": "./checkpoints/"},
        },
        "finetune": {
            "training": {"max_steps": 8000, "warmup_steps": 100},
            "dataset": {"train_data_path": "/data/chat/"},
            "paths": {"checkpoint_dir": "./checkpoints_chat/"},
        },
    }

    merged = apply_finetune_overrides(cfg)

    # 被覆盖的字段应使用 finetune 的值。
    assert merged["training"]["max_steps"] == 8000
    assert merged["training"]["warmup_steps"] == 100
    # 未覆盖的字段应保留 pretrain 的值。
    assert merged["training"]["learning_rate"] == 3.0e-4
    assert merged["dataset"]["train_data_path"] == "/data/chat/"
    assert merged["dataset"]["data_format"] == "jsonl"
    assert merged["paths"]["checkpoint_dir"] == "./checkpoints_chat/"


def test_finetune_warmup_ratio_overrides_inherited_steps():
    """微调段显式给的 warmup_ratio 要压过继承来的 warmup_steps。

    warmup_steps 与 warmup_ratio 是二选一。不把继承来的 warmup_steps 清掉的话，
    配置里写下的 warmup_ratio 会被吃掉，实际跑的是继承来的固定步数。
    """
    cfg = {
        "model": {"max_seq_len": 256},
        "pretrain": {
            "training": {
                "max_steps": 100,
                "warmup_steps": 5,
                "batch_size": 4,
                "gradient_accumulation_steps": 2,
            },
        },
        "finetune": {
            "training": {"max_steps": 50, "warmup_ratio": 0.05},
        },
    }

    merged = apply_finetune_overrides(cfg)
    assert "warmup_steps" not in merged["training"]
    assert merged["training"]["warmup_ratio"] == 0.05

    merged = resolve_training_steps(merged)
    assert merged["training"]["warmup_steps"] == 2  # round(0.05 * 50)


def test_finetune_target_tokens_overrides_inherited_steps():
    """微调显式给 target_tokens 时，继承的 max_steps 不能抢先。"""
    cfg = {
        "model": {"max_seq_len": 256},
        "pretrain": {
            "training": {
                "max_steps": 100,
                "warmup_steps": 5,
                "batch_size": 4,
                "gradient_accumulation_steps": 2,
            },
        },
        "finetune": {"training": {"target_tokens": 2048}},
    }

    merged = apply_finetune_overrides(cfg)
    assert "max_steps" not in merged["training"]

    merged = resolve_training_steps(merged)
    assert merged["training"]["max_steps"] == 1  # 2048 / (256 * 4 * 2)


def test_resolve_training_steps_from_target_tokens():
    """target_tokens 应被换算成 max_steps = ceil(target / 每步 token 数)。"""
    cfg = {
        "model": {"max_seq_len": 2048},
        "training": {
            "batch_size": 4,
            "gradient_accumulation_steps": 32,
            "target_tokens": 3.0e9,
            "max_steps": None,
            "warmup_ratio": 0.02,
            "warmup_steps": None,
        },
    }
    resolved = resolve_training_steps(cfg)
    training = resolved["training"]

    # 4 * 32 * 2048 = 262144 token/step
    assert training["max_steps"] == 11445
    assert training["warmup_steps"] == 229


def test_resolve_training_steps_explicit_max_steps_wins():
    """显式给出的 max_steps 优先于 target_tokens。"""
    cfg = {
        "model": {"max_seq_len": 1024},
        "training": {
            "batch_size": 2,
            "gradient_accumulation_steps": 2,
            "target_tokens": 1.0e9,
            "max_steps": 50,
            "warmup_ratio": 0.1,
            "warmup_steps": None,
        },
    }
    resolved = resolve_training_steps(cfg)
    assert resolved["training"]["max_steps"] == 50
    assert resolved["training"]["warmup_steps"] == 5


def test_resolve_training_steps_requires_a_step_source():
    """既没有 max_steps 也没有 target_tokens 时必须报错。"""
    cfg = {
        "model": {"max_seq_len": 1024},
        "training": {
            "batch_size": 2,
            "gradient_accumulation_steps": 2,
            "max_steps": None,
            "target_tokens": None,
            "warmup_ratio": 0.1,
        },
    }
    with pytest.raises(ValueError, match="max_steps 或 target_tokens"):
        resolve_training_steps(cfg)


def test_consumer_config_token_budget_matches_comment():
    """consumer.yaml 注释中的 token 总量必须与实际计算值一致。"""
    cfg = load_config("consumer.yaml")
    training = cfg["pretrain"]["training"]
    model = cfg["model"]

    tokens_per_step = (
        training["batch_size"]
        * training["gradient_accumulation_steps"]
        * model["max_seq_len"]
    )
    assert tokens_per_step == 262144

    merged = resolve_training_steps(merge_pretrain_sections(cfg))
    total = tokens_per_step * merged["training"]["max_steps"]
    # target_tokens=3.0e9 → 向上取整后实际消耗的 token 略多于预算。
    assert 3.0e9 <= total < 3.0e9 + tokens_per_step


def test_consumer_finetune_uses_its_own_steps():
    """微调必须使用自己的步数与预热比例，不被预训练预算覆盖。"""
    cfg = load_config("consumer.yaml")
    merged = apply_finetune_overrides(cfg)
    merged = resolve_training_steps(merged)

    assert merged["training"]["max_steps"] == 2000
    assert merged["training"]["warmup_steps"] == 60
    assert merged["training"]["gradient_accumulation_steps"] == 1


def test_resolve_config_paths_uses_project_root(tmp_path):
    """相对路径应解析到项目根目录，而不是当前工作目录。"""
    cfg = {
        "pretrain": {
            "dataset": {
                "train_data_path": "./data",
                "tokenizer_path": "./tokenizer",
            },
            "paths": {"checkpoint_dir": "./checkpoints"},
        },
        "finetune": {"pretrained_checkpoint": "./pretrained"},
    }
    merged = merge_pretrain_sections(cfg)
    resolved = resolve_config_paths(merged, tmp_path)

    assert resolved["dataset"]["train_data_path"] == str(
        (tmp_path / "data").resolve()
    )
    assert resolved["dataset"]["tokenizer_path"] == str(
        (tmp_path / "tokenizer").resolve()
    )
    assert resolved["paths"]["checkpoint_dir"] == str(
        (tmp_path / "checkpoints").resolve()
    )
    assert resolved["finetune"]["pretrained_checkpoint"] == str(
        (tmp_path / "pretrained").resolve()
    )


def test_validate_training_config_rejects_missing_sections():
    with pytest.raises(ValueError, match="training"):
        validate_training_config({"model": {}})
