"""统一数据格式转换 — 将各阶段数据转为训练用 JSONL

训练数据格式：
{
  "id": "tomato_000123",
  "image": "images/xxx.jpg",
  "messages": [
    {"role": "user", "content": [{"type": "text", "text": "..."}, {"type": "image", "image": "..."}]},
    {"role": "assistant", "content": "..."}
  ],
  "meta": {...}
}

支持转换为：
- HF datasets 格式（Stage 2 SFT）
- DPO 偏好对格式（Stage 3）
- 纯文本 QA 格式（Stage 0 预训练）
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger("data.format")


# ──────────────────────────────────────────────
# Stage 2: SFT 训练数据
# ──────────────────────────────────────────────


def to_sft_hf_format(
    records: list[dict[str, Any]],
    image_root: Path,
) -> list[dict[str, Any]]:
    """转换为 HuggingFace 多模态 SFT 格式。

    输出：
    {
      "id": "...",
      "image": "/abs/path/to/image.jpg",
      "conversations": [
        {"from": "human", "value": "..."},
        {"from": "gpt", "value": "..."}
      ]
    }
    """
    result = []
    for r in records:
        msg_user = r["messages"][0]["content"]
        msg_asst = r["messages"][1]["content"]

        # 拼接用户文本（含图像路径）
        text_parts = []
        img_path = None
        for item in msg_user:
            if item["type"] == "text":
                text_parts.append(item["text"])
            elif item["type"] == "image":
                img_path = image_root / item["image"]

        human_value = "\n".join(text_parts)
        if img_path and img_path.exists():
            human_value += f"\n[图像: {img_path.name}]"

        result.append({
            "id": r["id"],
            "image": str(img_path) if img_path else None,
            "conversations": [
                {"from": "human", "value": human_value},
                {"from": "gpt", "value": msg_asst},
            ],
            "meta": r.get("meta", {}),
        })

    logger.info(f"SFT 数据转换: {len(result)} 条")
    return result


# ──────────────────────────────────────────────
# Stage 3: DPO 偏好对
# ──────────────────────────────────────────────


def to_dpo_pairs(
    good_records: list[dict[str, Any]],
    bad_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """构建 DPO 偏好对。

    输出：
    {
      "prompt": "...",
      "chosen": "...",
      "rejected": "..."
    }
    """
    pairs = []
    for good, bad in zip(good_records, bad_records):
        if good["id"] != bad["id"]:
            continue

        user_text = ""
        for item in good["messages"][0]["content"]:
            if item["type"] == "text":
                user_text += item["text"] + " "

        pairs.append({
            "id": good["id"],
            "prompt": user_text.strip(),
            "image": good.get("image"),
            "chosen": good["messages"][1]["content"],
            "rejected": bad["messages"][1]["content"],
            "meta": good.get("meta", {}),
        })

    logger.info(f"DPO 偏好对: {len(pairs)} 组")
    return pairs


# ──────────────────────────────────────────────
# Stage 0: 纯文本预训练数据
# ──────────────────────────────────────────────


def to_pretrain_text(records: list[dict[str, Any]]) -> list[str]:
    """提取纯文本用于因果语言建模。"""
    texts = []
    for r in records:
        # 只保留 user 文本 + assistant 回答
        parts = []
        for msg in r.get("messages", []):
            content = msg.get("content", "")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if item.get("type") == "text":
                        parts.append(item["text"])
        text = " ".join(parts).strip()
        if text:
            texts.append(text)

    logger.info(f"预训练文本: {len(texts)} 条")
    return texts


def save_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    logger.info(f"已保存 {len(records)} 条 → {output_path}")
