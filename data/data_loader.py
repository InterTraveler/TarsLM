"""预训练与微调语料加载工具。

本模块负责三件事：

1. 递归发现 txt/json/jsonl/parquet 语料，统一为 ``text`` 列；
2. 对原始文本做长度 / 语言 / 归一化 / 去重过滤；
3. 把语料分词后交给 Trainer —— 预训练默认走**序列打包**（sequence packing），
   把多篇文档拼进同一个定长块并构造块对角注意力掩码，消除 padding 浪费；
   微调关闭打包，按单条样本对齐对话模板。

按 ``eval_*`` / ``valid_*`` 文件名前缀分流训练集与验证集。
"""

import glob
import hashlib
import json
import os
import unicodedata
from collections.abc import Iterator, Sequence
from typing import Any, cast

import pyarrow.parquet as pq
import torch
from datasets import IterableDataset, concatenate_datasets
from transformers import PreTrainedTokenizerBase

from common.data_io import (
    DATA_FORMAT_EXTENSIONS,
    PARQUET_TEXT_COLUMN_CANDIDATES,
    iter_json_array_streaming,
)

# 文本过滤器单批处理条数
_FILTER_BATCH = 256
# 分词打包时的单批分词条数
_PACK_BATCH = 256


# =========================================================================
#  文本过滤器
# =========================================================================
def _cjk_ratio(text: str) -> float:
    """返回文本中日韩统一表意文字的占比，用于轻量语言识别。"""
    if not text:
        return 0.0
    cjk = sum(1 for ch in text if "一" <= ch <= "鿿")
    return cjk / len(text)


class _BloomFilter:
    """定长布隆过滤器，用于流式去重。

    逐条把摘要存进 Python set 会占用数百 MB 内存，布隆过滤器用固定字节数组
    换取有界内存。默认 2^28 位在约 800 万文档内误判率低于 0.3%，更大的语料
    需要调大 num_bits（1 亿文档约需 2^31 位）。
    """

    def __init__(self, num_bits: int = 1 << 28, num_hashes: int = 2):
        self._num_bits = num_bits
        self._num_hashes = num_hashes
        self._buffer = bytearray(num_bits // 8)

    def _positions(self, digest: bytes) -> list[int]:
        h1 = int.from_bytes(digest[:8], "little")
        h2 = int.from_bytes(digest[8:16], "little") | 1
        return [(h1 + i * h2) % self._num_bits for i in range(self._num_hashes)]

    def seen_or_add(self, digest: bytes) -> bool:
        """摘要已出现过返回 True；否则记录并返回 False。"""
        positions = self._positions(digest)
        already = all(self._buffer[p >> 3] & (1 << (p & 7)) for p in positions)
        for p in positions:
            self._buffer[p >> 3] |= 1 << (p & 7)
        return already

    def reset(self) -> None:
        """清空去重状态。"""
        self._buffer = bytearray(self._num_bits // 8)


class TextFilter:
    """对原始语料做长度 / 语言 / 归一化 / 去重过滤。

    所有过滤都在**分词之前**完成，可以显著减少无效的 tokenize 开销。
    """

    def __init__(
        self,
        min_chars: int = 0,
        max_chars: int = 0,
        language: str | None = None,
        language_min_ratio: float = 0.2,
        normalize: str | None = None,
        dedup: bool = False,
        dedup_bits: int = 1 << 28,
    ):
        self.min_chars = max(0, int(min_chars))
        self.max_chars = int(max_chars) if max_chars and int(max_chars) > 0 else 0
        self.language = (language or "").lower() or None
        self.language_min_ratio = float(language_min_ratio)
        self.normalize = (normalize or "").lower() or None
        if self.language not in (None, "zh"):
            raise ValueError(f"不支持的 language: {language}")
        if self.normalize not in (None, "nfc"):
            raise ValueError(f"不支持的 normalize: {normalize}")
        self.dedup = bool(dedup)
        self._bloom = _BloomFilter(num_bits=int(dedup_bits)) if dedup else None

    def __call__(self, text: str) -> str | None:
        """返回清洗后的文本；不合格时返回 None 表示丢弃。"""
        cleaned = text.strip()
        if not cleaned:
            return None

        if self.normalize == "nfc":
            # NFC 归一化：把组合字符统一成预组合形式，避免同一字因编码形式
            # 不同而切出不同的 token 序列。
            cleaned = unicodedata.normalize("NFC", cleaned)

        length = len(cleaned)
        if length < self.min_chars:
            return None
        if self.max_chars and length > self.max_chars:
            return None

        if self.language == "zh" and _cjk_ratio(cleaned) < self.language_min_ratio:
            return None

        if self._bloom is not None:
            digest = hashlib.blake2b(cleaned.encode("utf-8"), digest_size=16).digest()
            if self._bloom.seen_or_add(digest):
                return None

        return cleaned

    def reset(self) -> None:
        """清空去重状态。

        流式数据集会被反复遍历 —— ``datasets`` 的特征推断、打乱、以及跨 epoch
        的 ``repeat`` 都会重新调用同一个生成器。去重状态若跨遍历保留，第二遍
        就会把全部文档判为重复，数据集直接变空。因此每次重新进入语料读取
        之前都要重置。
        """
        if self._bloom is not None:
            self._bloom.reset()


# =========================================================================
#  文件发现与分流
# =========================================================================
def discover_data_files(
    data_dir: str,
    formats: list[str],
    file_prefix: str | tuple[str, ...] | None = None,
) -> list[str]:
    """递归发现指定格式的语料文件，并稳定排序去重。"""
    if os.path.isfile(data_dir):
        _validate_single_file_format(data_dir, formats)
        return [data_dir]

    unknown = [fmt for fmt in formats if fmt not in DATA_FORMAT_EXTENSIONS]
    if unknown:
        supported = ", ".join(DATA_FORMAT_EXTENSIONS)
        raise ValueError(f"不支持的数据格式: {', '.join(unknown)}，可选: {supported}")

    extensions = [ext for fmt in formats for ext in DATA_FORMAT_EXTENSIONS[fmt]]
    files: list[str] = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(data_dir, "**", f"*{ext}"), recursive=True))

    if file_prefix is not None:
        files = [
            path
            for path in files
            if os.path.basename(path).startswith(file_prefix)
        ]
    return sorted(set(files))


def _validate_single_file_format(path: str, formats: list[str]) -> None:
    """校验命令行显式传入的单文件是否属于配置格式。"""
    valid_extensions = [
        ext for fmt in formats for ext in DATA_FORMAT_EXTENSIONS[fmt]
    ]
    if not any(path.endswith(ext) for ext in valid_extensions):
        supported = ", ".join(valid_extensions)
        raise ValueError(f"文件 {path} 与 data_format 不匹配，仅支持: {supported}")


def is_eval_file(path: str) -> bool:
    """按文件名前缀识别验证集文件。"""
    name = os.path.basename(path).lower()
    return name.startswith(("eval_", "valid_"))


def _has_any_example(dataset: IterableDataset) -> bool:
    """检查流式数据集是否至少包含一个样本。"""
    try:
        next(iter(dataset.take(1)))
    except StopIteration:
        return False
    return True


# =========================================================================
#  语料读取（带文本过滤）
# =========================================================================
def load_split(
    paths: list[str],
    text_column: str = "text",
    text_filter: TextFilter | None = None,
    keep_messages: bool = False,
    single_shard: bool = False,
) -> IterableDataset:
    """按扩展名分组流式加载数据，并统一为 ``text`` 列。

    ``keep_messages`` 为真时额外保留 ``messages`` 列，供对话微调渲染模板用。
    ``single_shard`` 为真时把文件列表打成 tuple，让所有文件在同一个分片里读取。
    """
    if not paths:
        raise ValueError("数据文件列表为空")

    txt_paths = [path for path in paths if path.endswith(".txt")]
    json_paths = [path for path in paths if path.endswith((".json", ".jsonl"))]
    parquet_paths = [path for path in paths if path.endswith(".parquet")]

    dedup = text_filter is not None and text_filter.dedup

    def sources(paths: list[str]) -> Sequence[str]:
        # datasets 按 list 参数分片，分片之间会重置过滤器，嵌套读取时还会再次按 worker 切分。
        return tuple(paths) if single_shard or dedup else paths

    parts: list[IterableDataset] = []

    if txt_paths:
        parts.append(_load_text_paths(sources(txt_paths), text_filter))
    if json_paths:
        parts.append(
            _load_json_paths(
                sources(json_paths), text_column=text_column, text_filter=text_filter,
                keep_messages=keep_messages,
            )
        )
    if parquet_paths:
        parts.append(_load_parquet_paths(sources(parquet_paths), text_column=text_column, text_filter=text_filter))

    if not parts:
        raise ValueError("没有可加载的数据文件")
    if not all(_has_any_example(part) for part in parts):
        raise ValueError("数据文件中没有解析到任何有效样本")
    return concatenate_datasets(parts)


def _iter_text_rows(
    paths: Sequence[str],
    text_filter: TextFilter | None = None,
) -> Iterator[dict]:
    """逐文件逐行读取纯文本，空行不参与训练。"""
    if text_filter is not None:
        text_filter.reset()
    for path in paths:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                text = line.strip()
                if not text:
                    continue
                if text_filter is not None:
                    text = text_filter(text)
                    if text is None:
                        continue
                yield {"text": text}


def _load_text_paths(
    paths: Sequence[str],
    text_filter: TextFilter | None = None,
) -> IterableDataset:
    """把纯文本文件包装为流式 IterableDataset。"""
    return IterableDataset.from_generator(
        _iter_text_rows,
        gen_kwargs={"paths": paths, "text_filter": text_filter},
    )


def _iter_json_rows(
    paths: Sequence[str],
    text_column: str,
    text_filter: TextFilter | None = None,
    keep_messages: bool = False,
) -> Iterator[dict]:
    """流式读取 JSON 数组或 JSONL 文件，统一为 ``text`` 字段。"""
    if text_filter is not None:
        text_filter.reset()
    for path in paths:
        if path.endswith(".jsonl"):
            yield from _iter_jsonl_rows(path, text_column, text_filter, keep_messages)
        else:
            for record_index, item in enumerate(
                iter_json_array_streaming(path),
                start=1,
            ):
                try:
                    row = _normalize_json_row(
                        item, path, text_column, keep_messages,
                        text_filter.normalize if text_filter else None,
                    )
                except (TypeError, ValueError) as exc:
                    print(
                        f"警告：跳过无法使用的 JSON 数组记录: "
                        f"{path}:{record_index}: {exc}"
                    )
                    continue
                if text_filter is not None:
                    filtered = text_filter(row["text"])
                    if filtered is None:
                        continue
                    row["text"] = filtered
                yield row


def _load_json_paths(
    paths: Sequence[str],
    text_column: str,
    text_filter: TextFilter | None = None,
    keep_messages: bool = False,
) -> IterableDataset:
    """把 JSON/JSONL 文件包装为流式 IterableDataset。"""
    return IterableDataset.from_generator(
        _iter_json_rows,
        gen_kwargs={
            "paths": paths,
            "text_column": text_column,
            "text_filter": text_filter,
            "keep_messages": keep_messages,
        },
    )


def _iter_jsonl_rows(
    path: str,
    text_column: str,
    text_filter: TextFilter | None = None,
    keep_messages: bool = False,
) -> Iterator[dict]:
    """逐行解析 JSONL 文件；单行损坏时告警并跳过。"""
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line_number, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                print(f"警告：跳过无法解析的 JSONL 行: {path}:{line_number}")
                continue
            try:
                row = _normalize_json_row(
                    item, path, text_column, keep_messages,
                    text_filter.normalize if text_filter else None,
                )
            except (TypeError, ValueError) as exc:
                print(
                    f"警告：跳过无法使用的 JSONL 行: "
                    f"{path}:{line_number}: {exc}"
                )
                continue
            if text_filter is not None:
                filtered = text_filter(row["text"])
                if filtered is None:
                    continue
                row["text"] = filtered
            yield row


def _iter_parquet_rows(
    paths: Sequence[str],
    text_column: str,
    text_filter: TextFilter | None = None,
) -> Iterator[dict]:
    """按批读取 Parquet 的文本列，避免一次性加载整张表。"""
    if text_filter is not None:
        text_filter.reset()
    for path in paths:
        with pq.ParquetFile(path) as parquet_file:
            column_names = parquet_file.schema.names
            if text_column not in column_names:
                raise ValueError(
                    f"parquet 文件缺少 {text_column} 列: {column_names}"
                )
            batches = parquet_file.iter_batches(
                batch_size=100_000,
                columns=[text_column],
            )
            for batch in batches:
                for value in batch.column(text_column).to_pylist():
                    text = str(value).strip() if value is not None else ""
                    if not text:
                        continue
                    if text_filter is not None:
                        text = text_filter(text)
                        if text is None:
                            continue
                    yield {"text": text}


def _load_parquet_paths(
    paths: Sequence[str],
    text_column: str,
    text_filter: TextFilter | None = None,
) -> IterableDataset:
    """把 Parquet 文件包装为流式 IterableDataset。"""
    return IterableDataset.from_generator(
        _iter_parquet_rows,
        gen_kwargs={"paths": paths, "text_column": text_column, "text_filter": text_filter},
    )


def _normalize_json_row(
    item: object,
    path: str,
    text_column: str,
    keep_messages: bool = False,
    normalize: str | None = None,
) -> dict:
    """校验并提取单个文本字段。

    keep_messages 为真时按对话记录处理：每条要有非空的 messages 列表，
    messages 原样带出供模板渲染，text 则取各条发言拼起来的内容，供长度
    过滤与去重使用。

    normalize 指定归一化方式（目前只有 nfc）。对话模式下逐条发言各自归一化：
    真正拿去渲染的是 messages，只归一化拼出来的 text 等于没做。
    """
    if not isinstance(item, dict):
        raise TypeError("记录不是 JSON 对象")

    if keep_messages:
        messages = item.get("messages")
        if not isinstance(messages, list) or not messages:
            raise TypeError("对话语料每条记录都要有非空的 messages 列表")
        for entry in messages:
            if not isinstance(entry, dict) or "role" not in entry or "content" not in entry:
                raise TypeError("messages 里每一项都要有 role 和 content")
            content = str(entry["content"])
            if normalize == "nfc":
                content = unicodedata.normalize("NFC", content)
            entry["content"] = content
        text = "\n".join(str(entry["content"]) for entry in messages)
        return {"text": text.strip(), "messages": messages}

    if text_column not in item:
        raise ValueError(f"缺少列 {text_column}: {list(item.keys())}")
    value = item[text_column]
    text = str(value).strip() if value is not None else ""
    return {"text": text}


# =========================================================================
#  分词：逐条（微调用） 与 打包（预训练用）
# =========================================================================
def _tokenize_examples(
    examples: dict,
    tok: PreTrainedTokenizerBase,
    max_seq_len: int,
) -> dict:
    """对一批文本做截断分词，返回可供 Trainer 消费的字段。

    两点约定：

    1. 结尾的 ``</s>`` **恰好出现一次**。分词器模板本身就会加 ``</s>``，
       只有当截断把它切掉时才补回来 —— 既保证模型始终能学到"文档到此结束"
       的终止边界，又不会出现重复的 ``</s>``（重复的 ``</s>`` 在打包路径下
       还会凭空多出一段"只含 EOS"的空文档）。
    2. ``attention_mask`` 必须原样带出。没有它，padding 位会被模型当成
       真实 token 参与注意力，微调就是在脏数据上训练。
    """
    # 预留一个位置给结尾标记：先按 max_seq_len - 1 截断，再补 </s>。
    encoded = tok(
        examples["text"],
        max_length=max_seq_len - 1,
        truncation=True,
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask")
    eos_id = tok.eos_token_id

    if eos_id is not None:
        # 结尾不是 </s> 说明截断把它切掉了，补回来（长度仍不超过 max_seq_len）
        input_ids = [
            ids if (ids and ids[-1] == eos_id) else ids + [eos_id]
            for ids in input_ids
        ]
        if attention_mask is not None:
            # 补了 token 就同步补 mask 位（EOS 是真实 token，mask 为 1）
            attention_mask = [
                mask + [1] if len(mask) < len(ids) else mask
                for mask, ids in zip(attention_mask, input_ids)
            ]

    result = {"input_ids": input_ids}
    if attention_mask is not None:
        result["attention_mask"] = attention_mask
    return result


def _tokenize_dataset(
    dataset: IterableDataset,
    tok: PreTrainedTokenizerBase,
    max_seq_len: int,
) -> IterableDataset:
    """延迟分词并移除原始文本列，避免 Trainer 侧缓存整份语料。"""
    return dataset.map(
        _tokenize_examples,
        batched=True,
        remove_columns=["text"],
        fn_kwargs={"tok": tok, "max_seq_len": max_seq_len},
    )


# =========================================================================
#  对话微调：模板渲染 + 回复段掩码
# =========================================================================
def _chat_token_ids(
    tok: PreTrainedTokenizerBase,
    messages: list[dict],
    add_generation_prompt: bool = False,
) -> list[int]:
    """把消息列表渲染成 token id 序列（不含 BOS）。"""
    # transformers 的存根把返回类型写成一大坨联合类型，这里按运行时事实收成 id 列表。
    rendered = cast(Any, tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=add_generation_prompt
    ))
    if hasattr(rendered, "get"):
        rendered = rendered["input_ids"]
    if rendered and isinstance(rendered[0], list):
        rendered = rendered[0]
    return [int(token) for token in cast(list, rendered)]


def _build_sft_sample(
    tok: PreTrainedTokenizerBase,
    messages: list[dict],
    max_seq_len: int,
) -> tuple[list[int], list[int]]:
    """渲染一条对话，返回 (input_ids, labels)。

    labels 只在助手回复处有效：用户发言和角色标记一律置 -100，回复正文和
    结尾的 <|end|> 保留，教模型"被问了要答、答完要停"。全序列计 loss 会让
    模型连用户发言一起学，跟实际生成行为对不上。

    回复区间靠渲染长度差定位。模板是前缀稳定的，渲染前 k 条消息的结果就是
    前 k+1 条的前缀，于是渲染 messages[:k+1] 比 messages[:k] 多出来的部分
    就是第 k 条消息；再减去发言头（<|assistant|>）的长度，剩下的就是回复
    正文。发言头的长度用 add_generation_prompt 前后渲染的长度差量出来。

    序列按完整轮次截断：宁可丢掉后面的轮次，也要保住一轮完整回复，否则
    截断后可能一条回复都不剩，样本就没有监督信号了。第一条回复都放不下
    时直接放弃这条样本。
    """
    bos_id = tok.bos_token_id if isinstance(tok.bos_token_id, int) else None
    offset = 1 if bos_id is not None else 0
    spans: list[tuple[int, int]] = []
    previous: list[int] = []
    kept = 0

    first_reply_end = next(
        (index + 1 for index, m in enumerate(messages) if m.get("role") == "assistant"),
        None,
    )
    if first_reply_end is None:
        return [], []

    for index in range(1, len(messages) + 1):
        current = _chat_token_ids(tok, messages[:index])
        if len(current) + offset > max_seq_len:
            if index <= first_reply_end:
                # 第一条回复都放不下，这条样本没有监督信号，放弃。
                return [], []
            break
        if messages[index - 1].get("role") == "assistant":
            head = (
                len(_chat_token_ids(tok, messages[:index - 1], add_generation_prompt=True))
                - len(previous)
            )
            spans.append((len(previous) + head, len(current)))
        previous = current
        kept = index

    if kept == 0:
        return [], []

    input_ids = ([bos_id] if bos_id is not None else []) + previous
    labels = [-100] * len(input_ids)
    for start, end in spans:
        for position in range(start + offset, end + offset):
            labels[position] = input_ids[position]
    return input_ids, labels


def _tokenize_chat_examples(
    examples: dict,
    tok: PreTrainedTokenizerBase,
    max_seq_len: int,
) -> dict:
    """把一批对话记录渲染成模板，并生成回复段掩码。"""
    input_ids: list[list[int]] = []
    labels: list[list[int]] = []
    for messages in examples["messages"]:
        ids, sample_labels = _build_sft_sample(tok, messages, max_seq_len)
        if not ids:
            # 连第一轮都放不下，这条样本没有监督信号，直接丢掉。
            continue
        input_ids.append(ids)
        labels.append(sample_labels)
    return {"input_ids": input_ids, "labels": labels}


def _tokenize_chat_dataset(
    dataset: IterableDataset,
    tok: PreTrainedTokenizerBase,
    max_seq_len: int,
) -> IterableDataset:
    """把对话记录渲染成模板并生成回复段掩码。"""
    columns = dataset.column_names
    return dataset.map(
        _tokenize_chat_examples,
        batched=True,
        batch_size=128,
        remove_columns=columns if columns else None,
        fn_kwargs={"tok": tok, "max_seq_len": max_seq_len},
    )


class SFTCollator:
    """把已带 labels 的对话样本拼成 batch。

    与 DataCollatorForLanguageModeling 的区别：labels 是数据侧按模板算好的
    （只在助手回复处有效），这里只负责右侧补齐并生成 attention_mask。
    """

    def __init__(self, tokenizer: PreTrainedTokenizerBase, max_seq_len: int):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        pad_id = tokenizer.pad_token_id
        self.pad_token_id = pad_id if isinstance(pad_id, int) else 0

    def __call__(self, features: list[dict]) -> dict:
        batch_size = len(features)
        seq_len = max(len(feature["input_ids"]) for feature in features)

        input_ids = torch.full(
            (batch_size, seq_len), self.pad_token_id, dtype=torch.long
        )
        labels = torch.full((batch_size, seq_len), -100, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, seq_len), dtype=torch.long)

        for row, feature in enumerate(features):
            length = len(feature["input_ids"])
            input_ids[row, :length] = torch.tensor(feature["input_ids"], dtype=torch.long)
            labels[row, :length] = torch.tensor(feature["labels"], dtype=torch.long)
            attention_mask[row, :length] = 1

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def _pack_stream(
    text_dataset: IterableDataset,
    tok: PreTrainedTokenizerBase,
    block_size: int,
    batch_size: int = _PACK_BATCH,
) -> Iterator[dict]:
    """把变长文档流式拼成固定长度块。

    每篇文档经分词器模板处理包装成 ``<s> ... </s>``；块内多篇文档首尾相接，
    文档边界由 ``</s>`` 标记。注意力掩码据此构造**块对角（block-diagonal）**
    结构，保证不同文档之间不会发生注意力交叉。

    不足一块的尾巴直接丢弃 —— 训练集按固定步数循环，损失可忽略。
    """
    buffer: list[int] = []

    def flush(texts: list[str]) -> Iterator[dict]:
        encoded = tok(texts, add_special_tokens=True)["input_ids"]
        for ids in encoded:
            if not ids:
                continue
            buffer.extend(ids)
            while len(buffer) >= block_size:
                yield {"input_ids": buffer[:block_size]}
                del buffer[:block_size]

    pending: list[str] = []
    for example in text_dataset:
        pending.append(example["text"])
        if len(pending) >= batch_size:
            yield from flush(pending)
            pending.clear()
    if pending:
        yield from flush(pending)


def _build_packed_dataset(
    text_dataset: IterableDataset,
    tok: PreTrainedTokenizerBase,
    block_size: int,
) -> IterableDataset:
    """把文本语料转成打包后的定长块数据集。"""
    return IterableDataset.from_generator(
        _pack_stream,
        gen_kwargs={"text_dataset": text_dataset, "tok": tok, "block_size": block_size},
    )


class PackedCollator:
    """把打包样本整理成 batch，并构造块对角注意力掩码。

    掩码同时满足两个条件：

    - **因果性**：位置 i 只能关注 j <= i；
    - **同文档**：位置 i 只能关注与自己处于同一篇文档的 j。

    因此不同文档之间不会发生注意力交叉，同时完全消除了 padding 浪费
    （打包出的块永远是满的）。

    掩码使用 bool 语义（True = 允许关注），比加性 float 掩码省一半显存。
    """

    def __init__(self, tokenizer: PreTrainedTokenizerBase, block_size: int):
        self.tokenizer = tokenizer
        self.block_size = block_size
        eos_id = tokenizer.eos_token_id if isinstance(tokenizer.eos_token_id, int) else None
        if eos_id is None:
            # 打包靠 </s> 划分文档边界，缺了 eos 就没法切
            raise ValueError("分词器缺少 eos token，无法做序列打包")
        self.eos_token_id = eos_id

    def __call__(self, features: list[dict]) -> dict:
        batch_size = len(features)
        seq_len = self.block_size

        pad_id = self.tokenizer.pad_token_id
        input_ids = torch.full(
            (batch_size, seq_len),
            pad_id if isinstance(pad_id, int) else 0,
            dtype=torch.long,
        )
        valid = torch.zeros((batch_size, seq_len), dtype=torch.bool)
        for i, feature in enumerate(features):
            ids = feature["input_ids"]
            input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            valid[i, : len(ids)] = True

        # 文档边界：每篇文档以 </s> 结尾。seg[i] = 位置 i 之前出现的 </s> 数量，
        # 同一篇文档内的所有位置共享同一个 seg 值。
        eos_mask = (input_ids == self.eos_token_id).long()
        seg = torch.cumsum(eos_mask, dim=1) - eos_mask

        # 因果掩码：causal[i, j] = (i >= j)，即位置 i 只能关注 j <= i。
        # 注意保持二维 (S, S)，后面再统一升到 (B, S, S) 参与广播。
        positions = torch.arange(seq_len)
        causal = positions.unsqueeze(1) >= positions.unsqueeze(0)          # (S, S)：j <= i
        same_doc = seg.unsqueeze(2) == seg.unsqueeze(1)                    # (B, S, S)
        allowed = causal.unsqueeze(0) & same_doc                           # (B, S, S)

        attention_mask = allowed.unsqueeze(1)                              # (B, 1, S, S)
        labels = input_ids.clone()
        # 文档首 token 与 padding 位都不是真实的预测目标，不计 loss。
        doc_start = torch.zeros_like(valid)
        doc_start[:, 0] = True
        doc_start[:, 1:] = seg[:, 1:] != seg[:, :-1]
        labels[~valid | doc_start] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


# =========================================================================
#  对外入口
# =========================================================================
def load_train_eval_data(
    cfg: dict,
    tok: PreTrainedTokenizerBase,
    data_dir: str | None = None,
    file_prefix: str | tuple[str, ...] | None = None,
    seed: int = 42,
    mode: str = "pretrain",
) -> tuple[IterableDataset, IterableDataset | None]:
    """扫描语料目录，按配置加载、过滤并分词训练/验证数据集。

    mode 为 "chat" 时按对话语料处理：每条记录要有 messages 列表，按聊天
    模板渲染并只在助手回复处计 loss；其余情况按预训练语料处理。
    """
    dc = cfg["dataset"]
    max_seq_len = cfg["model"]["max_seq_len"]
    packing = bool(dc.get("packing", False))
    data_dir = data_dir or dc["train_data_path"]
    is_chat = mode == "chat"

    data_format = dc.get("data_format")
    if data_format is None:
        raise ValueError(
            "配置缺少 dataset.data_format，必须显式指定语料格式（txt/json/jsonl/parquet）"
        )
    formats = [data_format] if isinstance(data_format, str) else list(data_format)
    if not formats:
        raise ValueError("dataset.data_format 不能为空，必须显式指定语料格式")
    if is_chat and set(formats) - {"json", "jsonl"}:
        raise ValueError(
            f"对话语料只支持 json / jsonl 格式，当前配置为 {formats}。"
            "每条记录要有 messages 列表，形如 "
            '{"messages": [{"role": "user", "content": "..."}, '
            '{"role": "assistant", "content": "..."}]}'
        )

    data_files = discover_data_files(
        data_dir,
        formats=formats,
        file_prefix=file_prefix,
    )
    if not data_files:
        format_desc = ", ".join(
            ext for fmt in formats for ext in DATA_FORMAT_EXTENSIONS[fmt]
        )
        raise FileNotFoundError(f"在 {data_dir} 下未找到 {format_desc} 文件")

    if os.path.isfile(data_dir):
        train_files = data_files
        eval_files: list[str] = []
    else:
        train_files = [path for path in data_files if not is_eval_file(path)]
        eval_files = [path for path in data_files if is_eval_file(path)]

    if not train_files:
        raise FileNotFoundError(f"在 {data_dir} 下未找到训练数据文件")

    print(f"发现 {len(train_files)} 个训练数据文件、{len(eval_files)} 个验证数据文件")
    for path in train_files:
        print(f"  训练数据: {path.replace(os.sep, '/')}")
    for path in eval_files:
        print(f"  验证数据: {path.replace(os.sep, '/')}")

    text_column = dc.get("text_column")
    if text_column is None:
        parquet_files = [path for path in train_files if path.endswith(".parquet")]
        if parquet_files:
            with pq.ParquetFile(parquet_files[0]) as parquet_file:
                schema_names = parquet_file.schema.names
            for candidate in PARQUET_TEXT_COLUMN_CANDIDATES:
                if candidate in schema_names:
                    text_column = candidate
                    break
            if text_column is None:
                raise ValueError(f"parquet 文件缺少 text/content 列: {schema_names}")
        else:
            text_column = "text"

    print(f"  文本列名: {text_column}")

    def make_filter() -> TextFilter:
        """新建一份过滤器。

        训练集与验证集必须各用各的实例：去重状态是有状态的，共享会让
        验证集里与训练集重复的文档被误删。

        对话模式只留去重和归一化。长度和语言是按独立文档定的标准，套到
        对话记录上会误伤：预训练配置里的 min_chars 是给长文档用的，一句
        短对话会被整条丢掉；语言过滤也会把夹了英文的正常对话丢掉。对话
        的超长由轮次截断处理，没有助手回复的记录另行判废。
        """
        dedup_bits = int(dc.get("dedup_bits", 1 << 28))
        if is_chat:
            return TextFilter(
                normalize=dc.get("normalize"),
                dedup=dc.get("dedup", False),
                dedup_bits=dedup_bits,
            )
        return TextFilter(
            min_chars=dc.get("min_chars", 0),
            max_chars=dc.get("max_chars", 0),
            language=dc.get("language"),
            language_min_ratio=dc.get("language_min_ratio", 0.2),
            normalize=dc.get("normalize"),
            dedup=dc.get("dedup", False),
            dedup_bits=dedup_bits,
        )

    text_filter = make_filter()
    if is_chat:
        print("  对话模式只做去重，长度与语言过滤不适用于对话记录")
    if text_filter.dedup:
        print("  已启用文档级去重（布隆过滤器）")
    if text_filter.language:
        print(f"  已启用语言过滤: {text_filter.language}")
    if text_filter.normalize:
        print(f"  已启用文本归一化: {text_filter.normalize}")

    train_dataset = load_split(
        train_files,
        text_column=text_column,
        text_filter=text_filter,
        keep_messages=is_chat,
        single_shard=packing,
    )
    eval_dataset = (
        load_split(
            eval_files,
            text_column=text_column,
            text_filter=make_filter(),
            keep_messages=is_chat,
        )
        if eval_files
        else None
    )
    if eval_dataset is not None:
        print("加载验证数据完成")
    else:
        print("未发现 eval_* / valid_* 验证文件，已跳过评估")

    if is_chat:
        # 对话语料按聊天模板渲染，只在助手回复处计 loss。
        print("  已启用对话模板渲染与回复段掩码")
        train_dataset = _tokenize_chat_dataset(train_dataset, tok, max_seq_len)
        if not _has_any_example(train_dataset):
            raise ValueError(f"在 {data_dir} 下没有解析到任何有效训练样本")
        train_dataset = train_dataset.shuffle(seed=seed, buffer_size=10_000)
        if cfg.get("training", {}).get("max_steps"):
            train_dataset = train_dataset.repeat(None)
        if eval_dataset is not None:
            eval_dataset = _tokenize_chat_dataset(eval_dataset, tok, max_seq_len)
            if not _has_any_example(eval_dataset):
                raise ValueError(f"在 {data_dir} 下没有解析到任何有效验证样本")
        return train_dataset, eval_dataset

    if packing:
        print(f"  已启用序列打包（block_size={max_seq_len}）")
        train_dataset = _build_packed_dataset(train_dataset, tok, max_seq_len)
    else:
        train_dataset = _tokenize_dataset(train_dataset, tok, max_seq_len)
    if not _has_any_example(train_dataset):
        raise ValueError(f"在 {data_dir} 下没有解析到任何有效训练样本")
    train_dataset = train_dataset.shuffle(seed=seed, buffer_size=10_000)
    if cfg.get("training", {}).get("max_steps"):
        train_dataset = train_dataset.repeat(None)
    if eval_dataset is not None:
        # 验证集**不做打包**。打包是为训练期吞吐做的优化，用在评估上有两个害处：
        #   1. 不足一块的尾巴会被直接丢弃，最多静默扔掉 max_seq_len-1 个 token；
        #   2. 验证语料偏小时可能凑不满一块，整个验证集变成空集。
        # 评估要的是覆盖全部验证 token 的干净损失，所以逐条对齐。
        eval_dataset = _tokenize_dataset(eval_dataset, tok, max_seq_len)
        if not _has_any_example(eval_dataset):
            raise ValueError(f"在 {data_dir} 下没有解析到任何有效验证样本")
    return train_dataset, eval_dataset
