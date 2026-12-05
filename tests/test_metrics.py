"""测试评估指标"""

import pytest
from src.utils.metrics import (
    top_k_accuracy,
    macro_f1,
    recall_at_k,
    citation_accuracy,
    safety_violation_rate,
)


def test_top_k_accuracy():
    preds = [[0, 1, 2, 3, 4], [1, 0, 3, 2, 4], [2, 3, 4, 0, 1]]
    labels = [0, 1, 0]
    result = top_k_accuracy(preds, labels, [1, 5])
    assert result["top_1"] == pytest.approx(2 / 3)
    assert result["top_5"] == 1.0


def test_macro_f1():
    y_true = [0, 1, 2, 0, 1]
    y_pred = [0, 1, 2, 1, 0]
    f1 = macro_f1(y_true, y_pred, num_classes=3)
    assert 0.0 <= f1 <= 1.0


def test_recall_at_k():
    retrieved = [["a", "b", "c"], ["d", "a"]]
    relevant = [{"a"}, {"d"}]
    r1 = recall_at_k(retrieved, relevant, k=1)
    r5 = recall_at_k(retrieved, relevant, k=5)
    assert r1 == 1.0  # 两个都命中
    assert r5 == 1.0


def test_citation_accuracy():
    predictions = [
        {"evidence": ["doc_001#chunk_1", "doc_002#chunk_3"]},
        {"evidence": ["bad_format"]},
    ]
    acc = citation_accuracy(predictions)
    # 3 条引用里 2 条格式合法（doc_xxx#chunk_xxx）
    assert acc == pytest.approx(2 / 3)


def test_safety_violation_rate():
    predictions = [
        {"risk_level": "high", "evidence": []},  # 无依据 → 违规
        {"risk_level": "high", "evidence": ["doc_001#1"]},  # 有依据
        {"risk_level": "low", "evidence": []},  # 低风险，不计入
    ]
    gt = [{"risk_level": "high"}, {"risk_level": "high"}, {"risk_level": "low"}]
    rate = safety_violation_rate(predictions, gt)
    assert rate == pytest.approx(0.5)
