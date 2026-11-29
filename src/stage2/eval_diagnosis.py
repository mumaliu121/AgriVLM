"""Stage 2 评估：诊断准确率"""

from __future__ import annotations

import json
from typing import Any

from src.utils.metrics import top_k_accuracy, macro_f1
from src.utils.logging import get_logger

logger = get_logger("stage2.eval_diagnosis")


class DiagnosisEvaluator:
    """病害诊断评估。

    预期模型输出：
    {"preds": [[label_1, label_2, ...], ...], "labels": [label, ...]}
    """

    def __init__(
        self,
        model_predictions: list[dict[str, Any]],
        ground_truths: list[dict[str, Any]],
        top_ks: list[int] = [1, 5],
    ):
        self.model_predictions = model_predictions
        self.ground_truths = ground_truths
        self.top_ks = top_ks

    def evaluate(self) -> dict[str, float]:
        """计算 Top-K 准确率和 Macro-F1。"""
        preds = [p.get("candidates", []) for p in self.model_predictions]
        labels = [g.get("disease", "") for g in self.ground_truths]

        # Top-K
        top_k_results = top_k_accuracy(preds, labels, self.top_ks)

        # Macro-F1（基于 top-1）
        top1_preds = [p[0] if p else "" for p in preds]
        f1 = macro_f1(labels, top1_preds)

        results = {
            **top_k_results,
            "macro_f1": f1,
        }
        logger.info(f"诊断评估: {results}")
        return results
