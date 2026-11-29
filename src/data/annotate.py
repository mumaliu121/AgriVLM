"""标注工具 — Label Studio 对接 + Cohen's Kappa 一致性检查"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger("data.annotate")

# 病害类别体系（可根据实际扩展）
DISEASE_CATEGORIES = [
    "early_blight", "late_blight", "powdery_mildew", "downy_mildew",
    "rust", "anthracnose", "bacterial_spot", "yellow_mosaic_virus",
    "aphid", "whitefly", "caterpillar", "spider_mite", "other",
]

SEVERITY_LEVELS = ["none", "mild", "moderate", "severe"]

GROWTH_STAGES = ["seedling", "vegetative", "flowering", "fruiting", "harvest"]


# ──────────────────────────────────────────────
# 标注 Schema
# ──────────────────────────────────────────────

ANNOTATION_SCHEMA = {
    "crop": str,           # 作物名称
    "disease": str,        # DISEASE_CATEGORIES 之一
    "severity": str,       # SEVERITY_LEVELS 之一
    "growth_stage": str,   # GROWTH_STAGES 之一
    "affected_part": str,  # leaf | fruit | stem | root | whole
    "symptom_description": str,
    "treatment": list[str],
    "pesticide_name": str,
    "dosage": str,
    "safety_interval_days": int,
    "annotator": str,
    "confidence": float,   # 0-1
}


def validate_annotation(ann: dict[str, Any]) -> list[str]:
    """校验单条标注，返回错误列表（空表示有效）。"""
    errors = []
    for field, expected_type in ANNOTATION_SCHEMA.items():
        if field not in ann:
            errors.append(f"缺少字段: {field}")
    if ann.get("disease") not in DISEASE_CATEGORIES:
        errors.append(f"disease 值 '{ann.get('disease')}' 不在类别列表中")
    if ann.get("severity") not in SEVERITY_LEVELS:
        errors.append(f"severity 值 '{ann.get('severity')}' 不在级别列表中")
    return errors


# ──────────────────────────────────────────────
# Cohen's Kappa
# ──────────────────────────────────────────────


def cohen_kappa(rater1: list[str], rater2: list[str], categories: list[str] | None = None) -> float:
    """计算两位标注员的 Cohen's Kappa 一致性系数。

    Kappa = (p_o - p_e) / (1 - p_e)
    - p_o: 观测一致率
    - p_e: 期望一致率
    """
    n = len(rater1)
    assert n == len(rater2), "两位标注员标注数量不一致"

    cats = categories or list(set(rater1 + rater2))
    p_o = sum(1 for a, b in zip(rater1, rater2) if a == b) / n

    # 期望一致率
    p_e = 0.0
    for c in cats:
        p1 = rater1.count(c) / n
        p2 = rater2.count(c) / n
        p_e += p1 * p2

    if p_e >= 1.0:
        return 1.0
    return (p_o - p_e) / (1 - p_e)


def consistency_report(
    annotations_by_rater: dict[str, list[dict[str, Any]]],
    field: str = "disease",
) -> dict[str, float]:
    """计算多标注员在指定字段上的两两 Kappa。"""
    raters = list(annotations_by_rater.keys())
    results: dict[str, float] = {}
    for i in range(len(raters)):
        for j in range(i + 1, len(raters)):
            r1, r2 = raters[i], raters[j]
            a1 = [ann[field] for ann in annotations_by_rater[r1]]
            a2 = [ann[field] for ann in annotations_by_rater[r2]]
            n = min(len(a1), len(a2))
            kappa = cohen_kappa(a1[:n], a2[:n])
            results[f"{r1} vs {r2}"] = round(kappa, 4)
    return results


# ──────────────────────────────────────────────
# 统一数据格式输出
# ──────────────────────────────────────────────


def to_unified_format(
    image_path: str,
    symptom_text: str,
    ann: dict[str, Any],
    sample_id: str,
) -> dict[str, Any]:
    """将标注结果转换为 AgriVLM 统一 JSON 格式（见 README）。"""

    user_content = [
        {"type": "text", "text": symptom_text},
        {"type": "image", "image": image_path},
    ]

    treatment_str = ann.get("treatment", ["无"])
    pesticide = ann.get("pesticide_name", "未检索到")
    dosage = ann.get("dosage", "未检索到")
    safety_days = ann.get("safety_interval_days", 0)

    assistant_content = (
        f"根据图像和描述，考虑{ann.get('disease', '未知病害')}。"
        f"严重程度: {ann.get('severity', '未知')}。"
        f"建议用药: {pesticide}，剂量: {dosage}，安全间隔期: {safety_days} 天。"
    )

    return {
        "id": sample_id,
        "image": image_path,
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        "meta": {
            "crop": ann.get("crop", "unknown"),
            "disease": ann.get("disease", "unknown"),
            "severity": ann.get("severity", "unknown"),
            "growth_stage": ann.get("growth_stage", "unknown"),
            "affected_part": ann.get("affected_part", "unknown"),
            "annotator": ann.get("annotator", "unknown"),
            "confidence": ann.get("confidence", 0.0),
        },
    }


def save_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    """保存为 JSONL 格式。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    logger.info(f"已保存 {len(records)} 条 → {output_path}")
