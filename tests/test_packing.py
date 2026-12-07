"""序列打包（sequence packing）与文本过滤的单元测试。

打包是预训练最重要的效率优化：多篇文档拼进同一个定长块，消除 padding 浪费。
代价是需要**块对角（block-diagonal）注意力掩码** —— 不同文档之间绝不能
互相看见，否则就是静默的标签污染，比不打包更糟。

本文件重点验证掩码的因果性与文档隔离性。
"""

import pytest
import torch

from data.data_loader import PackedCollator, TextFilter
from tests.utils import make_config


class _StubTokenizer:
    """PackedCollator 只需要 pad/eos 两个 id。"""

    pad_token_id = 0
    eos_token_id = 9


@pytest.fixture
def collator():
    return PackedCollator(_StubTokenizer(), block_size=8)


class TestPackedCollator:
    """块对角掩码的正确性。"""

    def test_shapes(self, collator):
        """输出的 input_ids / labels / attention_mask 形状正确。"""
        features = [{"input_ids": list(range(8))}, {"input_ids": list(range(8))}]
        batch = collator(features)

        assert batch["input_ids"].shape == (2, 8)
        assert batch["labels"].shape == (2, 8)
        assert batch["attention_mask"].shape == (2, 1, 8, 8)
        assert batch["attention_mask"].dtype == torch.bool

    def test_labels_skip_document_start(self, collator):
        """文档首 token 由上一篇文档预测，不计 loss。"""
        features = [{"input_ids": [1, 2, 3, 4, 5, 6, 7, 8]}]
        batch = collator(features)
        assert batch["labels"].tolist() == [[-100, 2, 3, 4, 5, 6, 7, 8]]

    def test_short_row_pads_are_not_supervised(self, collator):
        """eval 样本不打包，补齐位和文档首 token 的 label 必须是 -100。"""
        batch = collator([{"input_ids": [1, 2, 3]}])
        assert batch["labels"].tolist() == [[-100, 2, 3, -100, -100, -100, -100, -100]]

    def test_mask_is_causal(self, collator):
        """位置 i 绝不能看到 j > i 的未来 token。"""
        features = [{"input_ids": [1, 2, 3, 4, 5, 6, 7, 8]}]
        mask = collator(features)["attention_mask"][0, 0]
        for i in range(8):
            for j in range(8):
                if j > i:
                    assert not bool(mask[i, j]), f"位置 {i} 泄漏到了未来位置 {j}"

    def test_documents_are_isolated(self, collator):
        """不同文档之间不能互相看见。

        构造的块结构（eos=9）：
          位置 0,1,2,3  -> 文档 A（3 是 A 的结尾标记）
          位置 4,5,6    -> 文档 B（6 是 B 的结尾标记）
          位置 7        -> 文档 C
        """
        features = [{"input_ids": [1, 5, 6, 9, 7, 8, 9, 3]}]
        mask = collator(features)["attention_mask"][0, 0]

        # 文档 B 的首个 token 看不到文档 A 的任何内容
        assert not bool(mask[4, 0])
        assert not bool(mask[4, 3])
        # 文档 B 内部可以互相看见
        assert bool(mask[4, 4])
        assert bool(mask[6, 4])
        assert bool(mask[5, 4])
        # 文档 A 内部可以互相看见（含自己的结尾标记）
        assert bool(mask[3, 0])
        assert bool(mask[3, 2])
        # 文档 C 与前面所有文档隔离
        assert not bool(mask[7, 0])
        assert not bool(mask[7, 6])
        assert bool(mask[7, 7])

    def test_eos_belongs_to_its_own_document(self, collator):
        """结尾标记本身属于它终止的那篇文档，后续文档看不到它。"""
        features = [{"input_ids": [1, 5, 6, 9, 7, 8, 9, 3]}]
        mask = collator(features)["attention_mask"][0, 0]

        # 文档 A 的结尾标记（位置 3）能看到文档 A 的开头
        assert bool(mask[3, 0])
        # 文档 B 的首个 token 看不到文档 A 的结尾标记
        assert not bool(mask[4, 3])

    def test_no_fully_masked_rows(self, collator):
        """任何一行都必须至少能看到自己，否则 SDPA 会产生 NaN。"""
        features = [{"input_ids": [1, 5, 6, 9, 7, 8, 9, 3]}]
        mask = collator(features)["attention_mask"][0, 0]
        assert torch.all(mask.diagonal(dim1=-2, dim2=-1))

    def test_batch_rows_are_independent(self, collator):
        """同一 batch 内不同样本的掩码互不影响。"""
        features = [
            {"input_ids": [1, 5, 6, 9, 7, 8, 9, 3]},
            {"input_ids": [4, 4, 4, 4, 4, 4, 4, 4]},
        ]
        mask = collator(features)["attention_mask"]
        # 第 0 行第 4 个位置看不到第 0 行第 3 个位置（跨文档）
        assert not bool(mask[0, 0, 4, 3])
        # 第 1 行没有 EOS，整行属于同一文档
        assert bool(mask[1, 0, 7, 0])


class TestTextFilter:
    """文本过滤：长度 / 语言 / 归一化 / 去重。"""

    def test_length_filter(self):
        flt = TextFilter(min_chars=5, max_chars=10)
        assert flt("ab") is None
        assert flt("a" * 20) is None
        assert flt("a" * 8) is not None

    def test_nfc_normalization(self):
        # 分解形式 U+0041 U+0301 → 预组合形式 U+00C1
        decomposed = chr(0x41) + chr(0x301)
        composed = chr(0xC1)
        assert decomposed != composed
        result = TextFilter(normalize="nfc")(decomposed)
        assert result == composed

    def test_language_filter_zh(self):
        flt = TextFilter(language="zh", language_min_ratio=0.2)
        assert flt("这是一段中文文本，用于验证语言过滤器。") is not None
        assert flt("this is purely english text without any chinese") is None

    def test_dedup_drops_repeat(self):
        flt = TextFilter(dedup=True)
        text = "重复出现的文档内容"
        assert flt(text) is not None
        assert flt(text) is None

    def test_dedup_keeps_distinct(self):
        flt = TextFilter(dedup=True)
        assert flt("第一篇文档") is not None
        assert flt("第二篇文档") is not None

    def test_reset_clears_dedup_state(self):
        """reset 后同一批文本应重新被接受。

        流式数据集会被反复遍历（特征推断 / 打乱 / 跨 epoch 重复），
        去重状态若跨遍历存活，第二遍会把全部文档判为重复，数据集变空。
        """
        flt = TextFilter(dedup=True)
        text = "重复出现的文档内容"
        assert flt(text) is not None
        assert flt(text) is None

        flt.reset()
        assert flt(text) is not None


class TestCollatorModelContract:
    """collator 与模型之间的契约。

    打包链路上最容易出问题的地方不是单个函数，而是**接口对不上**：
    collator 产出的字段名对不上模型 forward 的参数名，或者 4D 掩码
    在注意力层里被当成加性掩码处理，都会静默地把训练带歪。
    这里把整条链路（collator → 4D 掩码 → 注意力 → 损失）连起来跑一遍。
    """

    def test_collator_keys_are_explicit_model_parameters(self, collator):
        """collator 产出的每个字段都必须是模型 forward 的显式参数。"""
        import inspect

        from model.model import TarsLMModel

        named = {
            name
            for name, param in inspect.signature(TarsLMModel.forward).parameters.items()
            if param.kind is not inspect.Parameter.VAR_KEYWORD
        }
        batch = collator([{"input_ids": list(range(8))}])
        for key in batch:
            assert key in named, f"collator 产出的 {key} 不是模型 forward 的显式参数"

    def test_model_consumes_packed_batch(self):
        """打包批走完整条链路后损失有限，且掩码语义未被破坏。"""
        from model.model import TarsLMModel

        config = make_config(vocab_size=32, num_layers=2, num_key_value_heads=2, max_seq_len=8, rope_theta=10000.0)
        model = TarsLMModel(config)
        collator = PackedCollator(_StubTokenizer(), block_size=8)

        # 块内含两篇完整文档（9 = EOS）与一篇未结束文档
        batch = collator([{"input_ids": [1, 5, 6, 9, 7, 8, 9, 3]}])
        out = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )

        assert out.loss is not None
        assert torch.isfinite(out.loss), "打包批经过完整前向后产生了非有限损失"
        assert torch.isfinite(out.logits).all()

    def test_block_diagonal_mask_matches_manual_expectation(self, collator):
        """掩码必须严格等于手工推导的块对角因果掩码。"""
        ids = [1, 5, 6, 9, 7, 8, 9, 3]
        mask = collator([{"input_ids": ids}])["attention_mask"][0, 0]

        # 手工推导：文档边界在 index 3 和 index 6（EOS 位置）
        boundaries = [i for i, t in enumerate(ids) if t == 9]
        expected = torch.zeros_like(mask)
        for i in range(len(ids)):
            doc_start = 0
            for b in boundaries:
                if b < i:
                    doc_start = b + 1
            for j in range(doc_start, i + 1):
                expected[i, j] = True

        assert torch.equal(mask, expected)
