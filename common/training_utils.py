"""训练配置辅助函数。

预训练入口和对话微调入口共用本模块，用来处理五件容易混淆的事情：

1. 把 YAML 中嵌套的 ``pretrain`` 配置提升到顶层；
2. 在预训练默认值之上叠加 ``finetune`` 覆盖值；
3. 把相对路径统一解析为项目内绝对路径；
4. 把 token 预算与 warmup 比例换算成具体的训练步数；
5. 按 transformers 版本给出"梯度检查点"训练参数的新旧名称。

这些函数只处理配置字典和路径，不创建模型、不加载数据，因此可以在普通
CPU 环境下安全测试，不会触发模型构建导致的显存溢出。
"""

import math
from dataclasses import fields as dc_fields
from pathlib import Path
from typing import Any

import torch
from transformers import TrainingArguments

# transformers v5 把 TrainingArguments.gradient_checkpointing 更名为
# activation_checkpointing（旧名仍可用但会告警，v6 删除），v4 只有旧名。
_SUPPORTS_ACTIVATION_CHECKPOINTING = (
    "activation_checkpointing" in {f.name for f in dc_fields(TrainingArguments)}
)


def activation_checkpointing_arg(enabled: bool) -> dict[str, bool]:
    """返回当前 transformers 版本对应的"梯度检查点"训练参数。"""
    if _SUPPORTS_ACTIVATION_CHECKPOINTING:
        return {"activation_checkpointing": enabled}
    return {"gradient_checkpointing": enabled}


def accelerator_available() -> bool:
    """是否存在可用加速器（GPU 等）：纯 CPU 环境应关闭 dataloader_pin_memory。"""
    if hasattr(torch, "accelerator"):  # torch >= 2.6
        return torch.accelerator.is_available()
    return torch.cuda.is_available()


TRAINING_REQUIRED_FIELDS = (
    "batch_size",
    "gradient_accumulation_steps",
    "learning_rate",
    "lr_scheduler",
    "max_grad_norm",
    "weight_decay",
    "adam_beta1",
    "adam_beta2",
    "adam_epsilon",
    "log_interval",
    "save_interval",
    "eval_interval",
    "keep_checkpoint_max",
    "use_mixed_precision",
    "precision",
)

MODEL_REQUIRED_FIELDS = (
    "vocab_size",
    "hidden_size",
    "num_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "intermediate_size",
    "max_seq_len",
)


def resolve_device() -> torch.device:
    """返回当前环境可用的推理/训练设备。"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _require_fields(cfg: dict[str, Any], section: str, fields) -> None:
    """检查配置段中的必填字段。"""
    section_cfg = cfg.get(section) or {}
    missing = [field for field in fields if field not in section_cfg]
    if missing:
        raise ValueError(
            f"配置文件缺少 {section} 字段: {', '.join(missing)}"
        )


def _require_positive_int(cfg: dict[str, Any], section: str, field: str) -> None:
    """检查正整数配置。"""
    value = cfg[section][field]
    if type(value) is not int or value <= 0:
        raise TypeError(f"{section}.{field} 必须为正整数")


def validate_training_config(cfg: dict[str, Any]) -> None:
    """校验预训练与微调入口所需的配置结构。"""
    required_sections = ("model", "training", "dataset", "paths")
    missing = [section for section in required_sections if section not in cfg]
    if missing:
        raise ValueError(f"配置文件缺少顶层字段: {', '.join(missing)}")

    _require_fields(cfg, "model", MODEL_REQUIRED_FIELDS)
    for field in (
        "vocab_size",
        "hidden_size",
        "num_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "intermediate_size",
        "max_seq_len",
    ):
        _require_positive_int(cfg, "model", field)

    _require_fields(cfg, "training", TRAINING_REQUIRED_FIELDS)
    training = cfg["training"]
    if not isinstance(training["use_mixed_precision"], bool):
        raise TypeError("training.use_mixed_precision 必须为布尔值")
    if training["precision"] not in {"fp16", "bf16"}:
        raise ValueError("training.precision 仅支持 fp16 或 bf16")

    # 训练步数：max_steps 与 target_tokens 二选一（由 resolve_training_steps 换算）
    if not training.get("max_steps") and not training.get("target_tokens"):
        raise ValueError("training 必须提供 max_steps 或 target_tokens 之一")
    # 预热：warmup_steps 与 warmup_ratio 二选一
    if not training.get("warmup_steps") and not training.get("warmup_ratio"):
        raise ValueError("training 必须提供 warmup_steps 或 warmup_ratio 之一")

    dataset = cfg["dataset"]
    if not dataset.get("data_format"):
        raise ValueError("dataset.data_format 不能为空")
    if not dataset.get("tokenizer_path"):
        raise ValueError("dataset.tokenizer_path 不能为空")
    if not dataset.get("train_data_path"):
        raise ValueError("dataset.train_data_path 不能为空")

    paths = cfg["paths"]
    if not paths.get("checkpoint_dir"):
        raise ValueError("paths.checkpoint_dir 不能为空")


def merge_pretrain_sections(cfg: dict[str, Any]) -> dict[str, Any]:
    """把 ``pretrain`` 中的三个子段复制到顶层。

    入口脚本习惯通过 ``cfg["training"]``、``cfg["dataset"]`` 和
    ``cfg["paths"]`` 访问配置，而 YAML 中这些字段位于 ``pretrain`` 下。
    这里统一提升到顶层，让预训练和微调代码可以复用同一套读取方式。

    函数会返回一个新字典，不修改调用方传入的 ``cfg``。
    """
    merged = dict(cfg)
    pretrain = merged.get("pretrain") or {}

    # 只复制实际存在的段，避免把 None 或空配置写入顶层。
    for section in ("training", "dataset", "paths"):
        if section in pretrain:
            merged[section] = dict(pretrain[section])

    return merged


def apply_finetune_overrides(cfg: dict[str, Any]) -> dict[str, Any]:
    """合并预训练默认值和微调覆盖值。

    微调配置通常只需要覆盖少数字段，例如 ``max_steps``、``learning_rate``
    或 ``train_data_path``。本函数先把预训练段提升到顶层，再逐项用
    ``finetune`` 的同名字段覆盖，未覆盖的字段继续继承预训练值。

    这样既能避免在两个 YAML 中重复维护完整训练参数，又能保证微调逻辑
    读到的是最终生效的完整配置。
    """
    merged = merge_pretrain_sections(cfg)
    finetune = merged.get("finetune") or {}

    for section in ("training", "dataset", "paths"):
        if section not in finetune:
            continue

        # 先复制已有默认值，再更新微调字段，避免破坏继承关系。
        section_cfg = dict(merged.get(section) or {})
        section_cfg.update(finetune[section])

        # warmup_steps 与 warmup_ratio 二选一（见 resolve_training_steps）。
        # 微调段显式给了哪个就以哪个为准，另一个要清掉：继承来的 warmup_steps
        # 会让 warmup_ratio 失效，配置里写的比例根本没被用上。
        if finetune[section].get("warmup_ratio"):
            section_cfg.pop("warmup_steps", None)
        elif finetune[section].get("warmup_steps"):
            section_cfg.pop("warmup_ratio", None)

        # 同理：显式给了 target_tokens 时，别让继承的 max_steps 抢先。
        if finetune[section].get("target_tokens") and not finetune[section].get("max_steps"):
            section_cfg.pop("max_steps", None)

        merged[section] = section_cfg

    return merged


def resolve_training_steps(cfg: dict[str, Any]) -> dict[str, Any]:
    """把 token 预算与 warmup 比例换算成 ``max_steps`` / ``warmup_steps``。

    换算规则（显式值优先）：

    - ``max_steps`` 显式给出时直接使用；否则用 ``target_tokens`` 除以
      每个 optimizer step 消耗的 token 数推导。
    - ``warmup_steps`` 显式给出时直接使用；否则用 ``warmup_ratio``
      乘以 ``max_steps`` 推导。

    每个 step 的 token 数 = max_seq_len × batch_size × gradient_accumulation_steps。
    非打包模式下批次按实际长度补齐，实际参与训练的 token 会少于这个估算。

    就地修改并返回 ``cfg``。
    """
    training = cfg.get("training")
    if not training:
        raise ValueError("配置缺少 training 段，无法推导训练步数")

    model = cfg.get("model") or {}
    seq_len = model.get("max_seq_len")
    batch_size = training.get("batch_size")
    accum = training.get("gradient_accumulation_steps")
    if not seq_len or not batch_size or not accum:
        raise ValueError("推导训练步数需要 model.max_seq_len 与 training.batch_size/gradient_accumulation_steps")

    tokens_per_step = int(seq_len) * int(batch_size) * int(accum)
    if tokens_per_step <= 0:
        raise ValueError("每个 optimizer step 的 token 数必须大于 0")

    if not training.get("max_steps"):
        target_tokens = training.get("target_tokens")
        if not target_tokens:
            raise ValueError("training 必须提供 max_steps 或 target_tokens 之一")
        training["max_steps"] = math.ceil(float(target_tokens) / tokens_per_step)

    if not training.get("warmup_steps"):
        warmup_ratio = training.get("warmup_ratio")
        if warmup_ratio is None:
            raise ValueError("training 必须提供 warmup_steps 或 warmup_ratio 之一")
        training["warmup_steps"] = max(1, round(float(warmup_ratio) * training["max_steps"]))

    return cfg


def resolve_config_paths(cfg: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """把 YAML 中的相对路径解析到项目根目录。

    Hugging Face Trainer 的 ``output_dir``、数据路径和分词器路径都不应依赖
    启动脚本时的当前工作目录，因此在这里统一解析一次。
    """
    base = Path(project_root).resolve()

    def resolve(path: Any) -> Any:
        if not isinstance(path, str) or not path:
            return path
        parsed = Path(path)
        return str(parsed) if parsed.is_absolute() else str((base / parsed).resolve())

    dataset = cfg.get("dataset") or {}
    for key in ("train_data_path", "tokenizer_path"):
        if key in dataset:
            dataset[key] = resolve(dataset[key])

    paths = cfg.get("paths") or {}
    if "checkpoint_dir" in paths:
        paths["checkpoint_dir"] = resolve(paths["checkpoint_dir"])

    finetune = cfg.get("finetune") or {}
    if "pretrained_checkpoint" in finetune:
        finetune["pretrained_checkpoint"] = resolve(
            finetune["pretrained_checkpoint"]
        )
    return cfg
