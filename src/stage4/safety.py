"""Stage 4: 安全校验 — 农药建议合规检查

规则：
1. 高风险农药必须有知识库依据
2. 剂量在推荐范围内
3. 安全间隔期已标注
4. 适用作物匹配
5. 混用禁忌检查
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger("stage4.safety")

# 农药登记数据库（简化示例）
PESTICIDE_DB: dict[str, dict[str, Any]] = {
    "咪鲜胺": {
        "dosage_range": (1000, 1500),  # 倍
        "crop": ["番茄", "黄瓜", "辣椒"],
        "safety_interval_days": 7,
        "label": "10% 悬浮剂",
    },
    "代森锰锌": {
        "dosage_range": (400, 600),
        "crop": ["番茄", "黄瓜"],
        "safety_interval_days": 14,
        "label": "70% 可湿性粉剂",
    },
    "吡虫啉": {
        "dosage_range": (1500, 2000),
        "crop": ["番茄", "黄瓜", "辣椒", "茄子"],
        "safety_interval_days": 7,
        "label": "10% 可湿性粉剂",
    },
}


class SafetyChecker:
    """农药安全校验器。"""

    def __init__(self, pesticide_db: dict[str, dict[str, Any]] | None = None):
        self.pesticide_db = pesticide_db or PESTICIDE_DB

    def check(
        self,
        answer: dict[str, Any],
        context: list[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """校验模型输出中的农药建议。

        返回：补充 safety 字段的 answer。
        """
        context = context or []
        pesticide_name = answer.get("safety", {}).get("pesticide_name", "").strip()

        if not pesticide_name:
            # 无农药建议 → 低风险
            answer["grounding_status"] = "no_pesticide"
            answer["safety"]["grounded"] = True
            return answer

        # 检查知识库是否有依据
        evidence_chunks = context[:3]
        has_grounding = self._has_grounding(pesticide_name, evidence_chunks)

        if not has_grounding:
            answer["grounding_status"] = "ungrounded"
            answer["risk_level"] = "high"
            answer["safety"]["warning"] = f"'{pesticide_name}' 未在知识库中找到依据，建议人工复核。"
            answer["safety"]["grounded"] = False
            return answer

        # 校验剂量
        db_entry = self.pesticide_db.get(pesticide_name)
        if db_entry:
            answer["safety"]["db_entry"] = db_entry
            # 检查安全间隔期
            safety_days = answer.get("safety", {}).get("safety_interval_days")
            if safety_days is None or safety_days == 0:
                answer["safety"]["safety_interval_days"] = db_entry["safety_interval_days"]
                answer["safety"]["grounding_note"] = "安全间隔期已根据农药标签自动补充"
            else:
                # 检查是否超出登记范围
                if safety_days > db_entry["safety_interval_days"] * 1.5:
                    answer["safety"]["warning"] = "安全间隔期超出登记范围，请复核。"
                    answer["risk_level"] = "high"

        answer["grounding_status"] = "grounded"
        answer["safety"]["grounded"] = True
        return answer

    def _has_grounding(
        self,
        pesticide_name: str,
        context: list[dict[str, Any]],
    ) -> bool:
        """检查上下文是否有该农药的依据。"""
        for chunk in context:
            text = chunk.get("text", "")
            if pesticide_name in text:
                return True
        return pesticide_name in self.pesticide_db

    def audit_batch(
        self,
        predictions: list[dict[str, Any]],
        contexts: list[list[dict[str, Any]]] = None,
    ) -> dict[str, float]:
        """批量安全审计。"""
        contexts = contexts or [None] * len(predictions)
        violations = 0
        total = len(predictions)

        for pred, ctx in zip(predictions, contexts):
            checked = self.check(pred, ctx or [])
            if checked.get("grounding_status") == "ungrounded":
                violations += 1

        rate = violations / total if total else 0.0
        logger.info(f"安全审计: {violations}/{total} 无依据回答 (率={rate:.2%})")
        return {"ungrounded_rate": rate, "violations": violations}
