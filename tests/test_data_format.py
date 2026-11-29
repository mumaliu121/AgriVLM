"""测试数据格式转换"""

import pytest
from pathlib import Path
from src.data.format import to_sft_hf_format, to_dpo_pairs, to_unified_format


SAMPLE_RECORD = {
    "id": "tomato_001",
    "image": "images/xxx.jpg",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "叶片出现黄色斑点"},
                {"type": "image", "image": "images/xxx.jpg"},
            ],
        },
        {
            "role": "assistant",
            "content": "考虑早疫病",
        },
    ],
    "meta": {
        "crop": "tomato",
        "disease": "early_blight",
        "severity": 2,
        "source": "field",
    },
}


def test_to_sft_hf_format(tmp_path):
    records = [SAMPLE_RECORD]
    result = to_sft_hf_format(records, image_root=tmp_path)
    assert len(result) == 1
    assert "conversations" in result[0]
    assert result[0]["conversations"][0]["from"] == "human"


def test_to_dpo_pairs():
    good = {
        "id": "001",
        "image": "x.jpg",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "描述"}]},
            {"role": "assistant", "content": "正确回答"},
        ],
    }
    bad = {
        "id": "001",
        "image": "x.jpg",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "描述"}]},
            {"role": "assistant", "content": "错误回答"},
        ],
    }
    pairs = to_dpo_pairs([good], [bad])
    assert len(pairs) == 1
    assert pairs[0]["chosen"] == "正确回答"
    assert pairs[0]["rejected"] == "错误回答"
