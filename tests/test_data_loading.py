"""语料加载模块的单元测试。

覆盖递归文件发现、data_format 过滤、eval_*/valid_* 验证集分流、
多格式混合加载以及 load_train_eval_data 端到端行为。
"""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.data_loader import (
    SFTCollator,
    TextFilter,
    _build_sft_sample,
    _tokenize_examples,
    discover_data_files,
    is_eval_file,
    load_split,
    load_train_eval_data,
)


def _make_corpus(root: Path) -> Path:
    """构造一个混合格式的临时语料目录，供各测试用例复用。

    目录结构：
      corpus/
        train_data.json              训练用 JSON 数组（2 条）
        train_data.jsonl             训练用 JSONL（2 条）
        notes.txt                    训练用纯文本（2 行）
        sub/part-0000.snappy.parquet 训练用 Snappy Parquet（2 条）
        eval_data.json               验证用 JSON（2 条）
        valid_data.jsonl             验证用 JSONL（2 条）
    """
    # 子目录用于验证递归扫描能够穿透到深层目录
    sub = root / "sub"
    sub.mkdir(parents=True)

    # JSON 数组格式：整个文件是一个 [{"text": ...}, ...] 列表
    (root / "train_data.json").write_text(
        json.dumps([{"text": "json one"}, {"text": "json two"}], ensure_ascii=False),
        encoding="utf-8",
    )

    # JSONL 格式：每行一个 JSON 对象，逐行解析
    (root / "train_data.jsonl").write_text(
        '{"text": "jsonl one"}\n{"text": "jsonl two"}\n',
        encoding="utf-8",
    )

    # 纯文本格式：每行直接作为一条语料
    (root / "notes.txt").write_text("txt one\ntxt two\n", encoding="utf-8")

    # Parquet 格式：使用 .snappy.parquet 后缀，验证 HF 可识别该扩展名
    pq.write_table(
        pa.table({"text": ["parquet one", "parquet two"]}),
        sub / "part-0000.snappy.parquet",
        compression="snappy",
    )

    # eval_ 前缀文件应被识别为验证集
    (root / "eval_data.json").write_text(
        json.dumps(
            [{"text": "eval json one"}, {"text": "eval json two"}],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # valid_ 前缀文件同样应被识别为验证集
    (root / "valid_data.jsonl").write_text(
        '{"text": "valid jsonl one"}\n{"text": "valid jsonl two"}\n',
        encoding="utf-8",
    )
    return root


def test_discover_data_files_recursive(tmp_path):
    """显式指定全部四种格式时应递归发现对应文件。

    只比较文件名而不比较完整路径，避免不同平台（Windows/Linux）路径分隔符差异。
    eval_ / valid_ 文件此时仍会被发现，后续再按前缀做训练/验证分流。
    """
    root = _make_corpus(tmp_path / "corpus")
    files = discover_data_files(str(root), formats=["txt", "json", "jsonl", "parquet"])
    names = {Path(f).name for f in files}
    assert names == {
        "train_data.json",
        "train_data.jsonl",
        "notes.txt",
        "part-0000.snappy.parquet",
        "eval_data.json",
        "valid_data.jsonl",
    }


def test_discover_data_files_invalid_format(tmp_path):
    """未知格式名应直接抛出 ValueError，避免配置写错后被静默忽略。"""
    with pytest.raises(ValueError):
        discover_data_files(str(tmp_path), formats=["yaml"])


def test_discover_data_files_rejects_single_file_format_mismatch(tmp_path):
    """显式传入单文件时，文件扩展名也必须匹配 data_format。"""
    path = tmp_path / "notes.txt"
    path.write_text("hello\n", encoding="utf-8")
    with pytest.raises(ValueError, match="data_format"):
        discover_data_files(str(path), formats=["json"])


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("eval_data.json", True),
        ("valid_data.jsonl", True),
        ("EVAL_data.json", True),
        ("train_data.json", False),
        ("data.parquet", False),
    ],
)
def test_is_eval_file(name, expected):
    """验证集识别规则：eval_ / valid_ 前缀为验证集，其余为训练集。

    大小写不敏感，因此 EVAL_data.json 也应命中；train_data.json 和普通 parquet
    不属于验证集。
    """
    assert is_eval_file(str(Path(name))) is expected


def test_load_split_is_repeatable_with_dedup(tmp_path):
    """同一份语料重复遍历必须得到相同结果。

    去重状态跨遍历存活时，第二遍会把全部文档判为重复，数据集直接变空 ——
    而流式数据集恰恰会被反复遍历（特征推断 / 打乱 / 跨 epoch 重复）。
    """
    path = tmp_path / "docs.jsonl"
    path.write_text(
        "\n".join(json.dumps({"text": f"文档 {index}"}) for index in range(5)) + "\n",
        encoding="utf-8",
    )
    flt = TextFilter(dedup=True)
    dataset = load_split([str(path)], text_column="text", text_filter=flt)

    first = [row["text"] for row in dataset]
    second = [row["text"] for row in dataset]
    assert len(first) == 5
    assert first == second


def test_load_split_single_shard_keeps_all_files(tmp_path):
    """打包读取必须在同一个分片内，否则 worker 会再次切分、漏掉文件。"""
    files = []
    for index in range(4):
        path = tmp_path / f"part-{index}.jsonl"
        path.write_text(json.dumps({"text": f"文档 {index}"}, ensure_ascii=False) + "\n", encoding="utf-8")
        files.append(str(path))

    dataset = load_split(files, text_column="text", single_shard=True)
    assert dataset.num_shards == 1
    assert len(list(dataset)) == 4


def test_load_split_dedup_covers_all_files(tmp_path):
    """去重必须跨文件生效；按文件重置过滤器会退化成单文件去重。"""
    files = []
    for name in ("a.jsonl", "b.jsonl"):
        path = tmp_path / name
        path.write_text(json.dumps({"text": "重复文档"}, ensure_ascii=False) + "\n", encoding="utf-8")
        files.append(str(path))

    flt = TextFilter(dedup=True)
    dataset = load_split(files, text_column="text", text_filter=flt)
    assert [row["text"] for row in dataset] == ["重复文档"]
    # 第二次遍历（新 epoch）要重置状态，否则会变成空集
    assert [row["text"] for row in dataset] == ["重复文档"]


def test_load_split_skips_malformed_jsonl(tmp_path):
    """JSONL 中单行损坏时应跳过并保留其他有效样本。"""
    path = tmp_path / "mixed.jsonl"
    path.write_text(
        '{"text": "good"}\nnot-json\n{"text": 123}\n',
        encoding="utf-8",
    )
    dataset = load_split([str(path)])
    assert [row["text"] for row in dataset] == ["good", "123"]


class _FakeTokenizer:
    """最小分词器替身。

    返回固定长度的 input_ids / attention_mask，避免测试依赖真实分词器模型；
    load_train_eval_data 内部只要求 tok 能按 batched 方式接收文本列表。
    结尾 token 刻意设为 eos_token_id，用来覆盖"结尾标记已存在则不重复补"的分支。
    """

    eos_token_id = 2
    bos_token_id = 1

    def __call__(self, texts, **kwargs):
        return {
            "input_ids": [[1, 2] for _ in texts],
            "attention_mask": [[1, 1] for _ in texts],
        }


def test_load_train_eval_data_splits_train_and_eval(tmp_path):
    """端到端验证显式配置全格式时的训练/验证分流与分词结果。

    显式全格式时：训练集 8 条（txt/json/jsonl/parquet 各 2 条），
    验证集 4 条（eval_data.json + valid_data.jsonl 各 2 条）。
    分词后数据集应包含 input_ids 和 attention_mask。
    """
    root = _make_corpus(tmp_path / "corpus")
    cfg = {
        "dataset": {
            "train_data_path": str(root),
            "data_format": ["txt", "json", "jsonl", "parquet"],
        },
        "model": {"max_seq_len": 64},
    }
    train_ds, eval_ds = load_train_eval_data(cfg, _FakeTokenizer())
    train_rows = list(train_ds)
    eval_rows = list(eval_ds)

    # 8 = 2 txt + 2 json + 2 jsonl + 2 parquet
    assert len(train_rows) == 8
    # 4 = 2 eval json + 2 valid jsonl
    assert len(eval_rows) == 4
    assert all("input_ids" in row for row in train_rows)
    assert all("attention_mask" in row for row in train_rows)
    assert all("input_ids" in row for row in eval_rows)
    assert all("attention_mask" in row for row in eval_rows)


@pytest.mark.parametrize("data_format", [None, []])
def test_load_train_eval_data_requires_non_empty_data_format(tmp_path, data_format):
    """配置缺少 data_format 或为空时应直接报错，data_format 必须显式指定。"""
    cfg = {
        "dataset": {"train_data_path": str(tmp_path)},
        "model": {"max_seq_len": 64},
    }
    if data_format is not None:
        cfg["dataset"]["data_format"] = data_format
    with pytest.raises(ValueError, match="data_format"):
        load_train_eval_data(cfg, _FakeTokenizer())


def test_load_train_eval_data_parquet_only(tmp_path):
    """配置 data_format: parquet 时只加载 parquet 语料。

    训练集应只剩 2 条 parquet 样本；目录中虽存在 eval_* / valid_* 的 json/jsonl，
    但格式过滤发生在分流之前，因此验证集为 None。
    """
    root = _make_corpus(tmp_path / "corpus")
    cfg = {
        "dataset": {"train_data_path": str(root), "data_format": "parquet"},
        "model": {"max_seq_len": 64},
    }
    train_ds, eval_ds = load_train_eval_data(cfg, _FakeTokenizer())
    assert len(list(train_ds)) == 2
    assert eval_ds is None


class _TruncatingTokenizer:
    """会真正按 max_length 截断的分词器替身。

    真实分词器的模板会加 <s> ... </s>，截断时可能把结尾的 </s> 切掉。
    这里用 template_eos 开关模拟"加/不加结尾标记"两种情况。
    """

    eos_token_id = 2
    bos_token_id = 1

    def __init__(self, total_tokens: int = 6, template_eos: bool = True):
        self.total_tokens = total_tokens
        self.template_eos = template_eos

    def __call__(self, texts, max_length=None, truncation=False, **kwargs):
        ids_list, mask_list = [], []
        for _ in texts:
            ids = list(range(3, 3 + self.total_tokens))
            if self.template_eos:
                ids = ids + [self.eos_token_id]
            if truncation and max_length is not None:
                ids = ids[:max_length]
            ids_list.append(ids)
            mask_list.append([1] * len(ids))
        return {"input_ids": ids_list, "attention_mask": mask_list}


class TestTokenizeExamples:
    """_tokenize_examples 的三条硬约定。"""

    def test_keeps_exactly_one_eos(self):
        """文本没被截断时，结尾标记已有就不该重复追加（否则会出现 </s></s>）。"""
        tok = _TruncatingTokenizer(total_tokens=3, template_eos=True)
        out = _tokenize_examples({"text": ["短文本"]}, tok, max_seq_len=10)

        ids = out["input_ids"][0]
        assert ids[-1] == tok.eos_token_id
        assert ids.count(tok.eos_token_id) == 1

    def test_restores_eos_when_truncation_cuts_it(self):
        """截断切掉结尾标记时必须补回来，且总长度不超过 max_seq_len。"""
        tok = _TruncatingTokenizer(total_tokens=6, template_eos=True)
        out = _tokenize_examples({"text": ["长文本"]}, tok, max_seq_len=5)

        ids = out["input_ids"][0]
        assert ids[-1] == tok.eos_token_id
        assert ids.count(tok.eos_token_id) == 1
        assert len(ids) == 5

    def test_carries_attention_mask(self):
        """attention_mask 必须带出，且长度与 input_ids 一致。

        缺了它，padding 位会被模型当成真实 token 参与注意力。
        """
        tok = _TruncatingTokenizer(total_tokens=6, template_eos=True)
        out = _tokenize_examples({"text": ["长文本"]}, tok, max_seq_len=5)

        assert "attention_mask" in out
        for ids, mask in zip(out["input_ids"], out["attention_mask"]):
            assert len(mask) == len(ids)
            assert all(bit == 1 for bit in mask)


# 假分词器的固定 id：角色标记、内容字符、结尾标记各占不同取值，
# 便于逐位置核对掩码。
_FAKE_ROLE_IDS = {"user": 10, "assistant": 11}
_FAKE_END_ID = 12


class _FakeChatTokenizer:
    """按聊天模板渲染消息的分词器替身。

    渲染规则：角色标记占 1 个 token，内容按字符拆 token，助手发言结尾补一个
    <|end|> token。
    """

    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        ids = []
        for message in messages:
            ids.append(_FAKE_ROLE_IDS[message["role"]])
            ids.extend(ord(ch) for ch in message["content"])
            if message["role"] == "assistant":
                ids.append(_FAKE_END_ID)
        if add_generation_prompt:
            ids.append(_FAKE_ROLE_IDS["assistant"])
        if not tokenize:
            return " ".join(str(i) for i in ids)
        return {"input_ids": ids}


class TestSFTMasking:
    """对话微调的回复段掩码。

    labels 只在助手回复处有效：用户发言和角色标记都屏蔽掉，否则模型会连
    用户说了什么一起学，跟实际生成行为对不上。
    """

    def test_labels_only_cover_assistant_reply(self):
        tok = _FakeChatTokenizer()
        messages = [
            {"role": "user", "content": "ab"},
            {"role": "assistant", "content": "cd"},
        ]
        input_ids, labels = _build_sft_sample(tok, messages, 64)

        assert input_ids == [1, 10, ord("a"), ord("b"), 11, ord("c"), ord("d"), 12]
        assert labels == [-100, -100, -100, -100, -100, ord("c"), ord("d"), 12]

    def test_labels_cover_every_assistant_turn(self):
        """多轮对话里每一轮助手回复都要计入监督。"""
        tok = _FakeChatTokenizer()
        messages = [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
            {"role": "assistant", "content": "d"},
        ]
        input_ids, labels = _build_sft_sample(tok, messages, 64)

        supervised = [input_ids[i] for i, label in enumerate(labels) if label != -100]
        assert supervised == [ord("b"), 12, ord("d"), 12]

    def test_truncates_by_whole_turn(self):
        """超长对话按完整轮次截断，保住已经放得下的回复。"""
        tok = _FakeChatTokenizer()
        messages = [
            {"role": "user", "content": "ab"},
            {"role": "assistant", "content": "cd"},
            {"role": "user", "content": "ef"},
            {"role": "assistant", "content": "gh"},
        ]
        input_ids, labels = _build_sft_sample(tok, messages, 10)

        assert len(input_ids) <= 10
        supervised = [input_ids[i] for i, label in enumerate(labels) if label != -100]
        assert supervised == [ord("c"), ord("d"), 12]

    def test_drops_sample_when_reply_does_not_fit(self):
        """第一条回复都放不下时放弃这条样本，避免留下没有监督信号的数据。"""
        tok = _FakeChatTokenizer()
        messages = [
            {"role": "user", "content": "abcd"},
            {"role": "assistant", "content": "efgh"},
        ]
        assert _build_sft_sample(tok, messages, 6) == ([], [])

    def test_drops_sample_without_assistant_reply(self):
        """没有助手发言的记录不是 SFT 样本，直接放弃。"""
        tok = _FakeChatTokenizer()
        messages = [{"role": "user", "content": "ab"}]
        assert _build_sft_sample(tok, messages, 64) == ([], [])


class TestSFTCollator:
    """对话 collator：右侧补齐，padding 位的 label 保持 -100。"""

    def test_pads_and_keeps_labels(self):
        tok = _FakeChatTokenizer()
        features = [
            {"input_ids": [1, 10, 2], "labels": [-100, -100, 2]},
            {"input_ids": [1, 10, 11, 12], "labels": [-100, -100, 11, 12]},
        ]
        batch = SFTCollator(tok, 16)(features)

        assert batch["input_ids"].tolist() == [[1, 10, 2, 0], [1, 10, 11, 12]]
        assert batch["attention_mask"].tolist() == [[1, 1, 1, 0], [1, 1, 1, 1]]
        assert batch["labels"].tolist() == [[-100, -100, 2, -100], [-100, -100, 11, 12]]


def test_load_train_eval_data_chat_mode(tmp_path):
    """对话模式按模板渲染，输出里只保留助手回复处的 label。"""
    path = tmp_path / "chat.json"
    path.write_text(
        json.dumps(
            [
                {
                    "messages": [
                        {"role": "user", "content": "ab"},
                        {"role": "assistant", "content": "cd"},
                    ]
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    cfg = {
        "dataset": {"train_data_path": str(path), "data_format": "json"},
        "model": {"max_seq_len": 64},
    }

    train_ds, _ = load_train_eval_data(cfg, _FakeChatTokenizer(), mode="chat")
    rows = list(train_ds)

    assert len(rows) == 1
    assert rows[0]["input_ids"] == [1, 10, ord("a"), ord("b"), 11, ord("c"), ord("d"), 12]
    assert rows[0]["labels"] == [-100, -100, -100, -100, -100, ord("c"), ord("d"), 12]


def test_chat_mode_rejects_non_json_formats(tmp_path):
    """对话语料只支持 json / jsonl，其他格式直接报错。"""
    cfg = {
        "dataset": {"train_data_path": str(tmp_path), "data_format": "txt"},
        "model": {"max_seq_len": 64},
    }
    with pytest.raises(ValueError, match="json"):
        load_train_eval_data(cfg, _FakeTokenizer(), mode="chat")


def test_chat_mode_keeps_short_conversations(tmp_path):
    """对话模式不吃预训练那套长度与语言过滤。

    min_chars 是给长文档定的标准，套到对话上会把短对话整条丢掉；语言过滤
    还会把夹了英文的正常对话丢掉。两条都得跳过。
    """
    path = tmp_path / "chat.json"
    path.write_text(
        json.dumps(
            [
                {
                    "messages": [
                        {"role": "user", "content": "你好"},
                        {"role": "assistant", "content": "在"},
                    ]
                },
                {
                    "messages": [
                        {"role": "user", "content": "ok"},
                        {"role": "assistant", "content": "yes"},
                    ]
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    cfg = {
        "dataset": {
            "train_data_path": str(path),
            "data_format": "json",
            "min_chars": 100,
            "max_chars": 20000,
            "language": "zh",
        },
        "model": {"max_seq_len": 64},
    }

    train_ds, _ = load_train_eval_data(cfg, _FakeChatTokenizer(), mode="chat")
    rows = list(train_ds)

    assert len(rows) == 2


def test_chat_mode_normalizes_message_content(tmp_path):
    """对话模式按配置对每条发言做 NFC 归一化。

    拿去渲染的是 messages，只归一化拼出来的 text 等于没做。
    """
    path = tmp_path / "chat.json"
    path.write_text(
        json.dumps(
            [
                {
                    "messages": [
                        {"role": "user", "content": "e\u0301"},
                        {"role": "assistant", "content": "\u00e9"},
                    ]
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    cfg = {
        "dataset": {
            "train_data_path": str(path),
            "data_format": "json",
            "normalize": "nfc",
        },
        "model": {"max_seq_len": 64},
    }

    train_ds, _ = load_train_eval_data(cfg, _FakeChatTokenizer(), mode="chat")
    rows = list(train_ds)

    assert len(rows) == 1
    # 归一化后是单个 é（U+00E9），不再是 e 加组合符号
    assert rows[0]["input_ids"] == [
        1, 10, ord("\u00e9"), 11, ord("\u00e9"), _FAKE_END_ID
    ]
