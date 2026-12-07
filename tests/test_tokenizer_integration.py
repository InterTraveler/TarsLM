"""真实分词器与模型配置的集成测试。"""

from pathlib import Path

import pytest
from transformers import AutoTokenizer

from chat import build_prompt
from chat_finetune import (
    CHAT_TEMPLATE,
    _validate_chat_control_tokens,
    _validate_tokenizer_vocab_size,
)
from data.data_loader import _build_sft_sample
from main_pretrain import build_model_config
from train_tokenizer import CHAT_CONTROL_TOKENS, train_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def trained_tokenizer(tmp_path):
    """用项目内置语料训练一个真实分词器，供多个用例复用。"""
    corpus = PROJECT_ROOT / "data" / "train_data" / "multi"
    train_tokenizer(
        corpus_path=str(corpus),
        output_dir=str(tmp_path),
        vocab_size=8000,
        data_format="json",
        no_progress=True,
    )
    return AutoTokenizer.from_pretrained(str(tmp_path))


def test_model_config_reads_real_tokenizer_ids(trained_tokenizer):
    """模型配置必须读取 HF tokenizer 实际分配的 special token ID。"""
    tokenizer = trained_tokenizer
    config = build_model_config(
        {
            "model": {
                "hidden_size": 64,
                "num_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "intermediate_size": 128,
                "max_seq_len": 64,
            },
            "training": {"z_loss": 0.0},
        },
        tokenizer,
    )

    assert config.vocab_size == len(tokenizer)
    assert config.pad_token_id == tokenizer.pad_token_id
    assert config.bos_token_id == tokenizer.bos_token_id
    assert config.eos_token_id == tokenizer.eos_token_id
    assert 0 <= config.pad_token_id < config.vocab_size
    assert 0 <= config.bos_token_id < config.vocab_size
    assert 0 <= config.eos_token_id < config.vocab_size


def test_train_tokenizer_reserves_chat_control_tokens(trained_tokenizer):
    """训练阶段必须把聊天控制 token 预留在普通子词区间之外。"""
    tokenizer = trained_tokenizer
    added_vocab = tokenizer.get_added_vocab()
    normal_vocab_size = len(tokenizer) - len(added_vocab)

    for token in CHAT_CONTROL_TOKENS:
        token_id = tokenizer.convert_tokens_to_ids(token)
        assert token in added_vocab
        assert token_id != tokenizer.unk_token_id
        assert token_id >= normal_vocab_size
    _validate_chat_control_tokens(tokenizer)


def test_validate_rejects_normal_subword_chat_control_token():
    """旧分词器把控制 token 学成普通子词时必须被拒绝。"""

    class _LegacyTokenizer:
        unk_token_id = 0

        def __len__(self):
            return 6

        @property
        def added_tokens_encoder(self):
            return {
                "<unk>": 0,
                "<pad>": 3,
                "<s>": 4,
                "</s>": 5,
            }

        def convert_tokens_to_ids(self, token):
            return {
                "<|user|>": 0,
                "<|assistant|>": 1,
                "<|end|>": 0,
            }[token]

    with pytest.raises(ValueError, match="未落在预留 ID 区间"):
        _validate_chat_control_tokens(_LegacyTokenizer())


def test_bpe_vocab_size_matches_requested(tmp_path):
    """BPE 训练后的词表长度必须等于配置的 vocab_size。

    语料必须足够"丰富"才能撑起目标词表：BPE 只能合并语料里真实出现过的
    字符对，字符种类不足时词表会小于请求值 —— 这是 BPE 的固有行为，不是缺陷。
    所以这里用足量的不同汉字构造语料，确保可合并空间远大于目标词表。
    """
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    chars = "".join(chr(0x4E00 + index) for index in range(300))
    lines = [
        chars[index % 300] + chars[(index * 7) % 300] + chars[(index * 13) % 300]
        for index in range(3000)
    ]
    (corpus / "data.txt").write_text("\n".join(lines), encoding="utf-8")

    train_tokenizer(
        corpus_path=str(corpus),
        output_dir=str(tmp_path / "out"),
        vocab_size=400,
        data_format="txt",
        no_progress=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(str(tmp_path / "out"))
    assert len(tokenizer) == 400


def test_bpe_has_no_unk_for_chinese(trained_tokenizer):
    """byte-level BPE 必须能无损还原中文，不应出现 <unk>。"""
    tokenizer = trained_tokenizer

    # 生僻字、emoji、代码符号都必须能 round-trip，不退化成 <unk>。
    for text in ("𠀀𪚥", "🙂🚀", "const x = 1;", "中文测试"):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        assert tokenizer.unk_token_id not in ids, f"{text} 出现了 <unk>"
        assert tokenizer.decode(ids) == text


def test_chat_vocab_size_rejects_smaller_tokenizer():
    """微调分词器词表小于 checkpoint 时必须显式报错。"""
    with pytest.raises(ValueError, match="小于 checkpoint 模型词表大小"):
        _validate_tokenizer_vocab_size(
            tokenizer_vocab_size=100,
            model_vocab_size=101,
        )

    _validate_tokenizer_vocab_size(
        tokenizer_vocab_size=100,
        model_vocab_size=100,
    )
    _validate_tokenizer_vocab_size(
        tokenizer_vocab_size=101,
        model_vocab_size=100,
    )


def test_training_sequence_matches_inference_prompt(trained_tokenizer):
    """训练序列必须和推理 prompt 逐 token 对得上。

    推理时 chat.build_prompt() 拼的是 bos 字符串 + 模板渲染结果，训练时
    _build_sft_sample() 拼的是 bos id + 模板渲染结果。两条路径只要有一处
    不一致（多一个 BOS、模板加换行之类），模型推理时的输入分布就和训练
    分布对不上，回复会明显变差，所以这里把它钉死。
    """
    tokenizer = trained_tokenizer
    tokenizer.chat_template = CHAT_TEMPLATE

    messages = [
        {"role": "user", "content": "今天天气怎么样"},
        {"role": "assistant", "content": "今天晴，气温二十度左右。"},
        {"role": "user", "content": "那我该穿什么"},
        {"role": "assistant", "content": "穿件外套就行，早晚有点凉。"},
    ]

    input_ids, labels = _build_sft_sample(tokenizer, messages, max_seq_len=512)

    # 推理侧：历史到当前用户发言为止，拼出来的 prompt
    prompt_ids = tokenizer(
        build_prompt(tokenizer, messages[:3]), add_special_tokens=False
    )["input_ids"]

    assert input_ids[0] == tokenizer.bos_token_id
    assert len(input_ids) > len(prompt_ids)
    # 推理 prompt 必须是训练序列的前缀
    assert input_ids[:len(prompt_ids)] == prompt_ids

    # 当前轮的 <|assistant|> 标记不算 loss，监督从 prompt 结束的那一位开始
    assert labels[len(prompt_ids) - 1] == -100
    assert labels[len(prompt_ids):] == input_ids[len(prompt_ids):]


def test_sft_labels_cover_reply_text_only(trained_tokenizer):
    """回复正文和 <|end|> 计 loss，角色标记不算。"""
    tokenizer = trained_tokenizer
    tokenizer.chat_template = CHAT_TEMPLATE

    reply_text = "今天晴，气温二十度左右。"
    question_text = "今天天气怎么样"
    messages = [
        {"role": "user", "content": question_text},
        {"role": "assistant", "content": reply_text},
    ]

    input_ids, labels = _build_sft_sample(tokenizer, messages, max_seq_len=512)

    assistant_id = tokenizer.convert_tokens_to_ids("<|assistant|>")
    end_id = tokenizer.convert_tokens_to_ids("<|end|>")
    marker = input_ids.index(assistant_id)
    reply_ids = tokenizer(reply_text, add_special_tokens=False)["input_ids"]
    question_ids = tokenizer(question_text, add_special_tokens=False)["input_ids"]

    # BOS、用户发言和 <|user|>、<|assistant|> 标记都不算 loss
    assert labels[0] == -100
    assert labels[1:2 + len(question_ids)] == [-100] * (1 + len(question_ids))
    assert labels[marker] == -100
    # 回复正文逐 token 落在标记之后，并且参与 loss
    assert input_ids[marker + 1:marker + 1 + len(reply_ids)] == reply_ids
    assert labels[marker + 1:marker + 1 + len(reply_ids)] == reply_ids
    # <|end|> 参与 loss：教模型答完就停
    assert labels[input_ids.index(end_id, marker)] == end_id
