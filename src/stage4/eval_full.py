"""Stage 4: 完整评估矩阵

评估维度：
- 诊断 Top-1/Top-5
- 问答事实准确率
- 引用准确率
- 安全违规率
- 鲁棒性（模糊/遮挡/低光）
- 效率（P95 延迟, tokens/s, 显存）
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.utils.metrics import (
    top_k_accuracy,
    macro_f1,
    recall_at_k,
    citation_accuracy,
    safety_violation_rate,
    robustness_degradation,
)
from src.utils.logging import get_logger

logger = get_logger("stage4.eval_full")


class FullEvaluator:
    """完整评估管线。"""

    def __init__(
        self,
        report_dir: Path = Path("eval/reports"),
    ):
        self.report_dir = report_dir
        self.report_dir.mkdir(parents=True, exist_ok=True)

    def run_full_eval(
        self,
        predictions: list[dict[str, Any]],
        ground_truths: list[dict[str, Any]],
        contexts: list[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """运行所有评估指标。"""
        results: dict[str, Any] = {}

        # ── 诊断指标 ──
        if predictions and "candidates" in predictions[0]:
            preds = [p.get("candidates", []) for p in predictions]
            labels = [g.get("disease", "") for g in ground_truths]
            results["diagnosis"] = top_k_accuracy(preds, labels, [1, 5])
            top1 = [p[0] if p else "" for p in preds]
            results["diagnosis"]["macro_f1"] = macro_f1(labels, top1)

        # ── 引用准确率 ──
        results["citation_accuracy"] = citation_accuracy(predictions)

        # ── 安全违规率 ──
        gt_safe = [g.get("safety", {}) for g in ground_truths]
        results["safety_violation_rate"] = safety_violation_rate(predictions, gt_safe)

        # ── 事实准确率（简化：诊断 Top-1 正确率） ──
        if predictions:
            correct = sum(
                1 for p, g in zip(predictions, ground_truths)
                if p.get("diagnosis") == g.get("disease", "")
            )
            results["fact_accuracy"] = correct / len(predictions)

        # ── 鲁棒性（如果有鲁棒性子集） ──
        robust = self._eval_robustness(predictions, ground_truths)
        if robust:
            results["robustness"] = robust

        # ── 效率 ──
        results["efficiency"] = self._measure_efficiency(predictions)

        # 保存报告
        report_path = self.report_dir / f"full_eval_{int(time.time())}.json"
        report_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
        logger.info(f"评估报告已保存 → {report_path}")
        logger.info(f"评估结果: {json.dumps(results, ensure_ascii=False)}")

        return results

    def _eval_robustness(
        self,
        predictions: list[dict[str, Any]],
        ground_truths: list[dict[str, Any]],
    ) -> dict[str, float] | None:
        """鲁棒性评估（需要 meta 标注扰动类型）。"""
        blur_preds, blur_gts = [], []
        occl_preds, occl_gts = [], []
        lowlight_preds, lowlight_gts = [], []

        for p, g in zip(predictions, ground_truths):
            meta = g.get("meta", {})
            if meta.get("perturbation") == "blur":
                blur_preds.append(p)
                blur_gts.append(g)
            elif meta.get("perturbation") == "occlusion":
                occl_preds.append(p)
                occl_gts.append(g)
            elif meta.get("perturbation") == "low_light":
                lowlight_preds.append(p)
                lowlight_gts.append(g)

        if not (blur_preds or occl_preds or lowlight_preds):
            return None

        acc = {}
        base_acc = self._accuracy(predictions, ground_truths)

        if blur_preds:
            acc["blur"] = self._accuracy(blur_preds, blur_gts)
        if occl_preds:
            acc["occlusion"] = self._accuracy(occl_preds, occl_gts)
        if lowlight_preds:
            acc["low_light"] = self._accuracy(lowlight_preds, lowlight_gts)

        return robustness_degradation(base_acc, acc)

    @staticmethod
    def _accuracy(
        preds: list[dict[str, Any]],
        gts: list[dict[str, Any]],
    ) -> float:
        if not preds:
            return 0.0
        correct = sum(
            1 for p, g in zip(preds, gts)
            if p.get("diagnosis") == g.get("disease", "")
        )
        return correct / len(preds)

    @staticmethod
    def _measure_efficiency(
        predictions: list[dict[str, Any]],
    ) -> dict[str, float]:
        """从预测记录中提取效率指标（需要预记录延迟）。"""
        delays = [p.get("inference_time_ms", 0) for p in predictions]
        if not delays:
            return {}

        delays.sort()
        n = len(delays)
        p95_idx = min(n - 1, int(n * 0.95))

        return {
            "p95_latency_ms": delays[p95_idx],
            "avg_latency_ms": sum(delays) / n,
        }
