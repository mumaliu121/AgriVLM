"""测试安全校验"""

import pytest
from src.stage4.safety import SafetyChecker


@pytest.fixture
def checker():
    return SafetyChecker()


def test_no_pesticide(checker):
    answer = {"diagnosis": "无", "safety": {}}
    result = checker.check(answer)
    assert result["grounding_status"] == "no_pesticide"
    assert result["safety"]["grounded"] is True


def test_ungrounded_pesticide(checker):
    answer = {
        "diagnosis": "早疫病",
        "safety": {"pesticide_name": "不存在的药"},
    }
    result = checker.check(answer)
    assert result["grounding_status"] == "ungrounded"
    assert result["risk_level"] == "high"


def test_grounded_pesticide(checker):
    context = [
        {"text": "咪鲜胺 10% 悬浮剂 1000-1500 倍液，安全间隔期 7 天", "chunk_id": 1},
    ]
    answer = {
        "diagnosis": "早疫病",
        "safety": {"pesticide_name": "咪鲜胺"},
    }
    result = checker.check(answer, context)
    assert result["grounding_status"] == "grounded"


def test_audit_batch(checker):
    preds = [
        {"diagnosis": "x", "safety": {"pesticide_name": "不存在的药"}},
        {"diagnosis": "y", "safety": {"pesticide_name": "咪鲜胺"}},
    ]
    report = checker.audit_batch(preds)
    assert report["violations"] == 1
    assert report["ungrounded_rate"] == 0.5
