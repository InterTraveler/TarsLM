# TarsLM

**English** | [中文](README_zh.md)

TarsLM is a small-scale LLM training project built for a **single consumer GPU**. It implements a decoder-only Transformer from scratch and covers the complete workflow — training a Hugging Face fast tokenizer, loading corpora, pretraining, chat fine-tuning, and interactive conversation — while staying compatible with the Hugging Face ecosystem, so you can train with `Trainer`, generate with `generate()`, and load the tokenizer with `AutoTokenizer`.

The positioning is deliberate: **train a genuinely usable Chinese small model on 8 GB ~ 24 GB of VRAM with a predictable compute budget.** Architecture, training recipe, and data pipeline are all aligned with the leading open-weight models (Llama 3 / Qwen3 / Gemma 3 / OLMo 3).

## Architecture

The architecture matches **the Llama 3 family**, scaled down proportionally:

| Module | File | Description |
| --- | --- | --- |
| Normalization | `model/norm.py` | Pre-Norm RMSNorm (eps 1e-6) |
| Position encoding | `model/rope.py` | RoPE with base 500000, supports explicit `position_ids` |
| Attention | `model/attention.py` | MHA / GQA + PyTorch SDPA (auto-selects the FlashAttention backend) + KV cache |
| Feed-forward network | `model/ffn.py` | SwiGLU, intermediate ≈ 3.5× hidden |
| Decoder layer | `model/decoder_layer.py` | Pre-Norm + residual, gradient checkpointing supported |
| Top-level model | `model/model.py` | Embedding + N layers + RMSNorm + lm_head, tied embedding and z-loss supported |

The same key trade-offs as Llama 3:

- **No bias** on any linear projection.
- **No dropout** — every major lab disables it for pretraining, so the option is not kept in the code at all.
- **Tied embeddings** — sharing input embedding and output layer saves meaningful parameters at small scale (Llama 3 8B uses a separate lm_head).
- **Gated SwiGLU FFN**.

### Key training features

- **Sequence packing**: pretraining packs multiple documents into one fixed-length block and uses a **block-diagonal attention mask** so documents never attend to each other. This removes padding waste entirely — effective token utilization goes from ~20% to 100%.
- **Token budget as a first-class citizen**: write `target_tokens` in the config and the framework derives `max_steps` for you. Changing the model or the corpus never requires recomputing step counts by hand.
- **z-loss**: constrains the magnitude of the logits' logsumexp for training stability (the approach used by PaLM and OLMo 3).
- **Data cleaning pipeline**: document-level deduplication (Bloom filter), length filtering, language identification (lightweight CJK-ratio heuristic), and NFC normalization — all applied *before* tokenization.
- **byte-level BPE tokenizer**: built from 256 bytes with **no out-of-vocabulary characters at all**, so rare Chinese characters, emoji, and code symbols round-trip losslessly. Combined with NFC normalization and Unicode-property pre-tokenization, it behaves well on Chinese text.

## Quick Start

### 1. Environment

Python 3.10+ is required (3.11 recommended). Both Windows and Linux are supported.

```bash
pip install -r requirements.txt
```

Install PyTorch to match your local CUDA version, for example CUDA 12.4:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

### 2. Prepare the Data

Pretraining corpora go in `data/train_data/multi/`, chat corpora in `data/train_data/chat/`.

**Pretraining data** (`data/train_data/multi/train_data.json`):

```json
[
  {"text": "First sentence."},
  {"text": "Second sentence."}
]
```

**Chat data** (`data/train_data/chat/chat_data.json`):

```json
[
  {
    "messages": [
      {"role": "user", "content": "Hello, who are you?"},
      {"role": "assistant", "content": "Hello! I am TarsLM."}
    ]
  },
  {
    "messages": [
      {"role": "user", "content": "What is AI?"},
      {"role": "assistant", "content": "AI is a key branch of computer science."}
    ]
  }
]
```

Chat records use the `messages` structure and never spell the control tokens by hand — `<|user|>`, `<|assistant|>`, and `<|end|>` are rendered by the template in `chat_finetune.py`. Multi-turn conversations just list the user and assistant messages in order. During fine-tuning only the assistant reply is counted for the loss; user turns and role markers are set to -100.

Chat mode reads `.json` / `.jsonl` only, one record per file with a `messages` field. Pretraining data still supports `.txt`, `.json`, `.jsonl`, and `.parquet`; text is read from the `text` field, and parquet additionally supports a `content` column.

Chat mode only deduplicates — the length and language filters are not applied there, because `min_chars` is sized for long documents and would drop short conversations entirely.

The chat format uses three special tokens: `<|user|>`, `<|assistant|>`, and `<|end|>`. They are reserved during tokenizer training so they are never learned as ordinary subwords — their embeddings therefore start fresh and reproducibly for fine-tuning.

### 3. Run the Whole Flow

After a fresh clone, one command covers "tokenizer → pretraining → chat fine-tuning":

```bash
python bootstrap.py
```

Or run only part of it:

```bash
python bootstrap.py --skip_pretrain --skip_finetune
```

Training the tokenizer on its own:

```bash
python train_tokenizer.py --corpus_paths ./data/train_data/multi/ ./data/train_data/chat/ \
    --data_format json --vocab_size 32000 --output ./data/tokenizer/
```

`train_tokenizer.py` arguments:

| Argument | Default | Description |
| --- | --- | --- |
| `--corpus` | `./data/train_data/` | Corpus directory or single file path; directories are loaded recursively |
| `--corpus_paths` | None | Multiple corpus directories or single file paths; takes precedence over `--corpus` |
| `--data_format` | Required | Corpus format: `txt` / `json` / `jsonl` / `parquet` |
| `--output` | `./data/tokenizer/` | Tokenizer output directory |
| `--vocab_size` | `32000` | Target vocabulary size |
| `--text_column` | Auto-detected | Parquet text column name |

### 4. Pretraining

Validate the environment with the smoke-test config first (runs on CPU, completes in about a minute):

```bash
python main_pretrain.py --config config/default.yaml
```

Formal training uses the single-GPU config:

```bash
python main_pretrain.py --config config/consumer.yaml
```

> The `/data/pretrain_corpus/` and `/data/tokenizer/` paths in `config/consumer.yaml` are placeholders — update them to your actual corpus directory before starting.

### 5. Resume Training

```bash
python main_pretrain.py --config config/consumer.yaml --resume latest
```

### 6. Chat Fine-Tuning

```bash
python chat_finetune.py --config config/consumer.yaml
```

### 7. Conversation

Interactive mode (carries multi-turn context automatically; `clear` resets history, `exit` / `quit` to leave):

```bash
python chat.py
```

Single-shot mode (generates one reply and exits, convenient for scripting):

```bash
python chat.py --prompt "Tell me about yourself"
```

`chat.py` arguments:

| Argument | Default | Description |
| --- | --- | --- |
| `--checkpoint_dir` | `./checkpoints_chat` | Fine-tuning output directory; the latest `checkpoint-n` is selected automatically |
| `--tokenizer` | Auto-inferred | Tokenizer directory |
| `--prompt` | None | If given, run in single-shot mode; otherwise start the interactive loop |
| `--max_new_tokens` | `128` | Maximum generated tokens per reply |
| `--temperature` | `0.8` | Sampling temperature |
| `--top_p` | `0.95` | Nucleus sampling threshold |

### 8. View Training Curves

```bash
tensorboard --logdir ./checkpoints
```

## Command-Line Arguments

`main_pretrain.py` supports overriding YAML values from the command line:

| Argument | Description |
| --- | --- |
| `--config` | Config file path; defaults to `config/default.yaml` |
| `--max_steps` | Override the maximum number of training steps |
| `--resume` | `latest`/`true` to auto-find the latest checkpoint, or a specific path |
| `--train_data_path` | Override the corpus directory; recursively loads files in the configured format |
| `--seed` | Random seed; defaults to `42` |

Validation files are auto-detected by the `eval_*` / `valid_*` filename prefixes. Evaluation is skipped when no validation files exist.

## Configuration Files

The project keeps just two configs, each with a clear role:

| File | Target hardware | Model size | Purpose |
| --- | --- | --- | --- |
| `config/default.yaml` | Any CPU/GPU | ~1M | Smoke test: verifies the whole pipeline (including packing) runs, in minutes |
| `config/consumer.yaml` | 8 GB ~ 24 GB single GPU | ~150M | Formal training: the workhorse single-GPU config |

Each YAML is organized into three top-level blocks: `model`, `pretrain`, and `finetune`. Pretraining and fine-tuning hyperparameters live under the `training`, `dataset`, and `paths` sub-blocks of `pretrain` and `finetune` respectively. The `finetune` block is read only during fine-tuning and only overrides fields of the same name from the pretraining config.

### Model Size Cheat Sheet

Model size and corpus size must be matched — an oversized model leaves token/param far too low (the industry rule of thumb is 20 tokens per parameter). Switching tiers only requires changing three numbers:

| Params | `hidden_size` | `num_layers` | `intermediate_size` | Fits corpus |
| --- | --- | --- | --- | --- |
| ~57M | 512 | 12 | 1792 | 1B tokens |
| ~150M | 768 | 16 | 2688 | 3B tokens |
| ~305M | 1024 | 20 | 3584 | 5-10B tokens |

### VRAM Notes

The dominant memory cost is the `logits` tensor (`batch × seq × vocab`). On an 8 GB card, `max_seq_len: 2048` with `batch_size: 4` is a safe starting point; on 24 GB you can go to `seq_len: 4096` with `batch_size: 12`, or raise `max_seq_len` to 4096 while keeping the batch small.

## Project Structure

```text
TarsLM/
├── config/
│   ├── default.yaml            # Smoke-test config
│   └── consumer.yaml           # Single-GPU training config
├── common/
│   ├── __init__.py
│   ├── checkpoint.py           # Checkpoint auto-discovery
│   ├── data_io.py              # Shared file parsing helpers
│   └── training_utils.py       # Config merging, path resolution, token budget derivation
├── data/
│   ├── __init__.py
│   ├── data_loader.py          # Corpus discovery, filtering, packing, collator
│   ├── train_data/             # Training corpora
│   │   ├── chat/               # Chat corpora
│   │   │   ├── chat_data.json
│   │   │   └── eval_chat_data.json
│   │   └── multi/              # Pretraining corpora
│   │       ├── eval_data.json
│   │       └── train_data.json
│   └── tokenizer/              # Tokenizer artifacts (tokenizer.json is gitignored)
├── model/
│   ├── __init__.py
│   ├── attention.py
│   ├── config.py
│   ├── decoder_layer.py
│   ├── ffn.py
│   ├── model.py
│   ├── norm.py
│   └── rope.py
├── tests/                      # Layered unit tests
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
├── checkpoints/                # Pretraining outputs (gitignored)
├── checkpoints_chat/           # Fine-tuning outputs (gitignored)
├── main_pretrain.py            # Pretraining entry point
├── bootstrap.py                # One-command tokenizer + pretraining + fine-tuning
├── chat_finetune.py            # Chat fine-tuning entry point
├── chat.py                     # Interactive / single-shot chat
├── train_tokenizer.py          # Tokenizer training script
├── pyproject.toml
├── requirements.txt
└── .gitignore
```

## Tests

```bash
pytest tests/ -v
```

The tests cover the basic modules (RoPE / RMSNorm), attention, FFN, Decoder, the full model, causality and document isolation of the packing mask, data filtering, config merging and token budget derivation, plus end-to-end behavior such as overfitting, weight sharing, KV cache, and the Hugging Face interfaces. Tests automatically select CPU or CUDA and fix both global and per-case random seeds for reproducibility.

## Acknowledgements

- [Llama (Meta)](https://arxiv.org/abs/2302.13971): RMSNorm, RoPE, SwiGLU, GQA, and other architectural designs
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388): Chinese byte-level BPE handling, z-loss, and other recipe details
- [OLMo 3](https://arxiv.org/abs/2512.13961): z-loss, data curation, and recipe transparency as references
- [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers): fast tokenizer training and serialization
- [Hugging Face Transformers](https://github.com/huggingface/transformers): model interfaces and the Trainer training framework
- [PyTorch](https://pytorch.org/): core computation framework

## License

MIT. See [LICENSE](LICENSE).
