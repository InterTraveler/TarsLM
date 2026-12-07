# TarsLM

**中文** | [English](README.md)

TarsLM 是一个面向**单张消费级显卡**的小规模 LLM 训练项目。它从零实现了一个 decoder-only Transformer，覆盖从训练分词器、加载语料、预训练、对话微调到交互式聊天的完整链路，同时保持与 Hugging Face 生态兼容 —— 可以用 `Trainer` 训练、用 `generate()` 生成、用 `AutoTokenizer` 加载分词器。

项目的定位很明确：**在 8GB ~ 24GB 单卡上，用可控的算力预算，训练出一个真正可用的中文小模型。** 为此，架构选择、训练配方和数据管线都向业界开源模型（Llama 3 / Qwen3 / Gemma 3 / OLMo 3）对齐。

## 架构

架构与 **Llama 3 系列保持一致**，只是把参数规模等比缩小：

| 模块 | 实现 | 说明 |
| --- | --- | --- |
| 归一化 | `model/norm.py` | Pre-Norm RMSNorm（eps 1e-6） |
| 位置编码 | `model/rope.py` | RoPE，base 500000，支持按 `position_ids` 精确定位 |
| 注意力 | `model/attention.py` | MHA / GQA + PyTorch SDPA（自动启用 FlashAttention 后端）+ KV Cache |
| 前馈网络 | `model/ffn.py` | SwiGLU，intermediate ≈ 3.5× hidden |
| Decoder 层 | `model/decoder_layer.py` | Pre-Norm + 残差，支持梯度检查点 |
| 顶层模型 | `model/model.py` | 嵌入 + N 层 + RMSNorm + lm_head，支持 tied embedding 与 z-loss |

与 Llama 3 相同的几个关键取舍：

- **无 bias**：所有线性投影都不带偏置。
- **无 dropout**：预训练阶段业界一律关闭，因此代码里干脆不保留这个开关。
- **tied embedding**：小模型下共享输入嵌入与输出层可以省下可观参数（Llama 3 8B 用的是独立 lm_head）。
- **SwiGLU 门控 FFN**。

### 关键训练特性

- **序列打包（sequence packing）**：预训练时把多篇文档拼进同一个定长块，并用**块对角注意力掩码**保证不同文档之间不会互相看见。这样彻底消除了 padding 浪费 —— 有效 token 占比从 ~20% 提升到 100%。
- **token 预算作为一等公民**：配置里写 `target_tokens`，框架自动换算成 `max_steps`。换模型或换语料时不用重算步数。
- **z-loss**：约束 logits 的 logsumexp 幅度，提升训练稳定性（PaLM / OLMo 3 采用的做法）。
- **数据清洗管线**：文档级去重（布隆过滤器）、长度过滤、语言识别（轻量 CJK 占比判定）、NFC 归一化，全部在分词之前完成。
- **byte-level BPE 分词器**：以 256 个字节为基础，**没有任何未登录字符**，生僻字、emoji、代码符号都能无损还原。配合 NFC 归一化与 Unicode-property 预切分，对中文尤其友好。

## 快速开始

### 1. 环境

需要 Python 3.10+（推荐 3.11）。Windows 与 Linux 均支持。

```bash
pip install -r requirements.txt
```

PyTorch 请按本地 CUDA 版本安装，例如 CUDA 12.4：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

### 2. 准备数据

预训练语料放在 `data/train_data/multi/`，对话语料放在 `data/train_data/chat/`。

**预训练语料**（`data/train_data/multi/train_data.json`）：

```json
[
  {"text": "第一句话。"},
  {"text": "第二句话。"}
]
```

**对话语料**（`data/train_data/chat/chat_data.json`）：

```json
[
  {
    "messages": [
      {"role": "user", "content": "你好，你是谁？"},
      {"role": "assistant", "content": "你好！我是 TarsLM。"}
    ]
  },
  {
    "messages": [
      {"role": "user", "content": "什么是人工智能？"},
      {"role": "assistant", "content": "人工智能是计算机科学的重要分支。"}
    ]
  }
]
```

对话语料用 messages 结构，标记不手写 —— `<|user|>`、`<|assistant|>`、`<|end|>` 由 `chat_finetune.py` 里的模板渲染，多轮对话只要按顺序把 user / assistant 消息排下去即可。微调时只对助手回复那段计 loss，用户发言和角色标记都置 -100。

对话模式只读 `.json` / `.jsonl`，每个文件一条记录，字段是 `messages`；预训练语料仍支持 `.txt`、`.json`、`.jsonl`、`.parquet`，文本取自 `text` 字段，parquet 额外支持 `content` 列。

对话模式只做去重，长度和语言过滤不套用 —— 预训练配置里的 `min_chars` 是给长文档定的标准，套到对话上会把短对话整条丢掉。

对话格式使用三个特殊 token：`<|user|>`、`<|assistant|>`、`<|end|>`。它们在分词器训练阶段就被预留，不会被当成普通子词学习，因此微调时对应的 embedding 是全新的、可复现的初始化。

### 3. 一键跑通全流程

新 clone 之后，一条命令完成"分词器 → 预训练 → 对话微调"：

```bash
python bootstrap.py
```

也可以只跑其中某一段：

```bash
python bootstrap.py --skip_pretrain --skip_finetune
```

单独训练分词器：

```bash
python train_tokenizer.py --corpus_paths ./data/train_data/multi/ ./data/train_data/chat/ \
    --data_format json --vocab_size 32000 --output ./data/tokenizer/
```

`train_tokenizer.py` 参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--corpus` | `./data/train_data/` | 语料目录或单文件路径，目录时递归加载 |
| `--corpus_paths` | None | 多个语料目录或单文件路径，优先于 `--corpus` |
| `--data_format` | 必填 | 语料格式：`txt` / `json` / `jsonl` / `parquet` |
| `--output` | `./data/tokenizer/` | 分词器输出目录 |
| `--vocab_size` | `32000` | 目标词表大小 |
| `--text_column` | 自动识别 | Parquet 的文本列名 |

### 4. 预训练

先用冒烟测试配置验证环境（CPU 也能跑，1 分钟内完成）：

```bash
python main_pretrain.py --config config/default.yaml
```

正式训练使用单卡配置：

```bash
python main_pretrain.py --config config/consumer.yaml
```

> `config/consumer.yaml` 里的 `/data/pretrain_corpus/` 与 `/data/tokenizer/` 是占位路径，启动前请改成实际语料目录。

### 5. 断点续训

```bash
python main_pretrain.py --config config/consumer.yaml --resume latest
```

### 6. 对话微调

```bash
python chat_finetune.py --config config/consumer.yaml
```

### 7. 对话

交互模式（自动携带多轮上下文，`clear` 清空历史，`exit` / `quit` 退出）：

```bash
python chat.py
```

单次模式（生成一段回复后退出，适合脚本化调用）：

```bash
python chat.py --prompt "介绍一下你自己"
```

`chat.py` 参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--checkpoint_dir` | `./checkpoints_chat` | 微调输出目录，自动选最新的 `checkpoint-n` |
| `--tokenizer` | 自动推断 | 分词器目录 |
| `--prompt` | None | 给出则进入单次模式，否则进入交互模式 |
| `--max_new_tokens` | `128` | 每次回复最多生成的 token 数 |
| `--temperature` | `0.8` | 采样温度 |
| `--top_p` | `0.95` | Nucleus 采样阈值 |

### 8. 查看训练曲线

```bash
tensorboard --logdir ./checkpoints
```

## 命令行参数

`main_pretrain.py` 支持从命令行覆盖 YAML 配置：

| 参数 | 说明 |
| --- | --- |
| `--config` | 配置文件路径，默认 `config/default.yaml` |
| `--max_steps` | 覆盖最大训练步数 |
| `--resume` | `latest`/`true` 自动找最新 checkpoint，或指定路径 |
| `--train_data_path` | 覆盖语料目录，递归加载配置指定格式的文件 |
| `--seed` | 随机种子，默认 `42` |

验证集文件按 `eval_*` / `valid_*` 前缀自动识别；找不到时跳过评估。

## 配置文件

项目只保留两份配置，职责清晰：

| 文件 | 目标硬件 | 模型规模 | 用途 |
| --- | --- | --- | --- |
| `config/default.yaml` | 任意 CPU/GPU | ~1M | 冒烟测试：验证整条管线（含打包路径）跑通，分钟级完成 |
| `config/consumer.yaml` | 8GB ~ 24GB 单卡 | ~150M | 正式训练：单卡主力配置 |

每个 YAML 按 `model` / `pretrain` / `finetune` 三个顶层区块组织。预训练和微调的超参分别位于 `pretrain` 与 `finetune` 下的 `training`、`dataset`、`paths` 子段。`finetune` 段仅在微调时读取，且只覆盖预训练配置中的同名字段。

### 模型规模速查

模型规格与语料规模必须匹配 —— 参数量过大会导致 token/param 严重不足（业界经验值是 20 token/param）。换档时只需改三个数字：

| 参数量 | `hidden_size` | `num_layers` | `intermediate_size` | 适配语料 |
| --- | --- | --- | --- | --- |
| ~57M | 512 | 12 | 1792 | 10 亿 token |
| ~150M | 768 | 16 | 2688 | 30 亿 token |
| ~305M | 1024 | 20 | 3584 | 50-100 亿 token |

### 显存提示

显存的主要开销是 `logits`（`batch × seq × vocab`）。在 8GB 卡上建议 `max_seq_len: 2048` + `batch_size: 4`；24GB 卡可放宽到 `seq_len: 4096` + `batch_size: 12`，或把 `max_seq_len` 提到 4096 而保持 batch 较小。

## 项目结构

```text
TarsLM/
├── config/
│   ├── default.yaml            # 冒烟测试配置
│   └── consumer.yaml           # 单卡正式训练配置
├── common/
│   ├── __init__.py
│   ├── checkpoint.py           # Checkpoint 自动发现
│   ├── data_io.py              # 共享文件解析辅助函数
│   └── training_utils.py       # 配置合并、路径解析、token 预算换算
├── data/
│   ├── __init__.py
│   ├── data_loader.py          # 语料发现、过滤、打包、collator
│   ├── train_data/             # 训练语料
│   │   ├── chat/               # 对话语料
│   │   │   ├── chat_data.json
│   │   │   └── eval_chat_data.json
│   │   └── multi/              # 预训练语料
│   │       ├── eval_data.json
│   │       └── train_data.json
│   └── tokenizer/              # 分词器产物（tokenizer.json 已被 gitignore）
├── model/
│   ├── __init__.py
│   ├── attention.py
│   ├── config.py
│   ├── decoder_layer.py
│   ├── ffn.py
│   ├── model.py
│   ├── norm.py
│   └── rope.py
├── tests/                      # 分层单元测试
│   ├── __init__.py
│   ├── conftest.py
│   ├── utils.py
│   ├── test_data_loading.py
│   ├── test_training_config.py
│   ├── test_bootstrap.py
│   ├── test_checkpoint.py
│   ├── test_config_validation.py
│   ├── test_tokenizer_integration.py
│   ├── test_packing.py
│   ├── test_l1_rope.py
│   ├── test_l2_rmsnorm.py
│   ├── test_l3_rotary.py
│   ├── test_l4_attention.py
│   ├── test_l5_ffn.py
│   ├── test_l6_decoder.py
│   └── test_l7_model.py
├── checkpoints/                # 预训练产物（gitignored）
├── checkpoints_chat/           # 微调产物（gitignored）
├── main_pretrain.py            # 预训练入口
├── bootstrap.py                # 一键：分词器 + 预训练 + 微调
├── chat_finetune.py            # 对话微调入口
├── chat.py                     # 交互 / 单次对话
├── train_tokenizer.py          # 分词器训练脚本
├── pyproject.toml
├── requirements.txt
└── .gitignore
```

## 测试

```bash
pytest tests/ -v
```

测试覆盖基础模块（RoPE / RMSNorm）、注意力、FFN、Decoder、完整模型、打包掩码的因果性与文档隔离性、数据过滤、配置合并与 token 预算换算，以及过拟合、权重共享、KV Cache、Hugging Face 接口等端到端行为。测试会自动选择 CPU 或 CUDA，并对全局与单用例分别固定随机种子以保证可复现。

## 致谢

- [Llama (Meta)](https://arxiv.org/abs/2302.13971)：RMSNorm、RoPE、SwiGLU、GQA 等架构设计
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)：byte-level BPE 的中文处理、z-loss 等训练配方
- [OLMo 3](https://arxiv.org/abs/2512.13961)：z-loss、数据清洗与配方透明度的参考
- [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers)：fast tokenizer 训练与序列化
- [Hugging Face Transformers](https://github.com/huggingface/transformers)：模型接口与 Trainer 训练框架
- [PyTorch](https://pytorch.org/)：核心计算框架

## 许可

MIT。见 [LICENSE](LICENSE)。
