"""Stage 4 组件单元测试（不依赖模型权重）"""

from __future__ import annotations

from pathlib import Path

from src.stage4.prompt_engine import PromptEngine
from src.stage4.rag import AgriRAG
from src.stage4.safety import SafetyChecker


def test_chunk_text_ids_and_overlap():
    rag = AgriRAG(index_path=Path("checkpoints/stage4/knowledge_index"))
    text = "甲" * 1000
    chunks = rag._chunk_text(text, "doc1", crop="apple", disease="apple_scab")
    assert len(chunks) >= 2
    assert all(c["disease"] == "apple_scab" for c in chunks)
    assert chunks[0]["chunk_id"] == "doc1_0000"
    assert len(chunks[0]["text"]) <= rag.chunk_size


def test_resolve_disease_alias():
    kb = {"cercospora", "haunglongbing", "healthy"}
    assert AgriRAG._resolve_disease("cercospora_leaf_spot_gray_leaf_spot", kb) == "cercospora"
    assert AgriRAG._resolve_disease("haunglongbing_citrus_greening", kb) == "haunglongbing"
    assert AgriRAG._resolve_disease("healthy", kb) == "healthy"
    assert AgriRAG._resolve_disease("unknown_disease", kb) == "unknown_disease"


def test_parse_json_with_fence():
    text = '```json\n{"diagnosis": "黑星病", "confidence": 0.8}\n```'
    parsed = PromptEngine._parse_json(text)
    assert parsed is not None
    assert parsed["diagnosis"] == "黑星病"


def test_normalize_fills_defaults():
    result = PromptEngine._normalize({"diagnosis": "x", "confidence": 2.0, "risk_level": "bad"})
    assert result["confidence"] == 1.0
    assert result["risk_level"] == "medium"
    assert isinstance(result["treatment"], list)


def test_safety_grounding():
    checker = SafetyChecker()
    grounded_ctx = [{"text": "喷施代森锰锌 600 倍液，安全间隔期 14 天"}]
    answer = {"safety": {"pesticide_name": "代森锰锌"}, "risk_level": "low"}
    checked = checker.check(answer, grounded_ctx)
    assert checked["grounding_status"] == "grounded"
    assert checked["safety"]["grounded"] is True

    ungrounded = checker.check(
        {"safety": {"pesticide_name": "某未知农药"}, "risk_level": "low"}, []
    )
    assert ungrounded["grounding_status"] == "ungrounded"
    assert ungrounded["risk_level"] == "high"
