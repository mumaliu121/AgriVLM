"""消融实验 — 证明每一步的增益

对比实验：
  Zero-shot Qwen2.5-VL
  → + CLIP 领域对齐
  → + SFT
  → + DPO
  → + RAG

每步指标：Top-1/Top-5 准确率、macro-F1、引用准确率
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.utils.metrics import top_k_accuracy, macro_f1, citation_accuracy
from src.utils.logging import get_logger, setup_logger

logger = get_logger("eval.ablation")


class AblationStudy:
    """消融实验管理器。"""

    def __init__(self, results_dir: Path = Path("eval/reports/ablation")):
        self.results_dir = results_dir
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.stages: list[dict[str, Any]] = []

    def add_stage(
        self,
        name: str,
        preds: list[dict[str, Any]],
        gts: list[dict[str, Any]],
        contexts: list[list[dict[str, Any]]] | None = None,
    ) -> dict[str, float]:
        """添加一个消融阶段的结果。"""
        preds_list = [p.get("candidates", []) for p in preds]
        labels = [g.get("disease", "") for g in gts]

        top1_5 = top_k_accuracy(preds_list, labels, [1, 5])
        top1_preds = [p[0] if p else "" for p in preds_list]
        f1 = macro_f1(labels, top1_preds)

        stage_result = {
            "stage": name,
            "top_1": top1_5.get("top_1", 0.0),
            "top_5": top1_5.get("top_5", 0.0),
            "macro_f1": f1,
            "n_samples": len(preds),
        }

        if contexts:
            stage_result["citation_accuracy"] = citation_accuracy(preds)

        self.stages.append(stage_result)
        logger.info(f"消融 {name}: {stage_result}")
        return stage_result

    def run_all(
        self,
        stage_configs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """按顺序跑所有消融阶段。"""
        for cfg in stage_configs:
            self.add_stage(
                cfg["name"],
                cfg["preds"],
                cfg["gts"],
                cfg.get("contexts"),
            )

        # 计算增量增益
        results = {"stages": self.stages, "gains": []}
        for i in range(1, len(self.stages)):
            prev, cur = self.stages[i - 1], self.stages[i]
            results["gains"].append({
                "from": prev["stage"],
                "to": cur["stage"],
                "top_1_gain_pp": (cur["top_1"] - prev["top_1"]) * 100,
                "top_5_gain_pp": (cur["top_5"] - prev["top_5"]) * 100,
            })

        # 保存
        report = self.results_dir / "ablation.json"
        report.write_text(json.dumps(results, ensure_ascii=False, indent=2))
        logger.info(f"消融报告 → {report}")
        return results


def run_ablation_cli(preds_dir: str, gts_path: str):
    """从命令行运行消融。"""
    setup_logger()
    study = AblationStudy()

    # 阶段 1: Zero-shot
    zs_path = Path(preds_dir) / "zero_shot.jsonl"
    if zs_path.exists():
        preds = [json.loads(l) for l in open(zs_path, encoding="utf-8")]
        gts = [json.loads(l) for l in open(gts_path, encoding="utf-8")]
        study.add_stage("Zero-shot Qwen2.5-VL", preds, gts)

    # 阶段 2: + CLIP 对齐
    clip_path = Path(preds_dir) / "clip_aligned.jsonl"
    if clip_path.exists():
        preds = [json.loads(l) for l in open(clip_path, encoding="utf-8")]
        study.add_stage("+ CLIP 领域对齐", preds, gts)

    # 阶段 3: + SFT
    sft_path = Path(preds_dir) / "sft.jsonl"
    if sft_path.exists():
        preds = [json.loads(l) for l in open(sft_path, encoding="utf-8")]
        study.add_stage("+ SFT (LoRA)", preds, gts)

    # 阶段 4: + DPO
    dpo_path = Path(preds_dir) / "dpo.jsonl"
    if dpo_path.exists():
        preds = [json.loads(l) for l in open(dpo_path, encoding="utf-8")]
        study.add_stage("+ DPO", preds, gts)

    # 阶段 5: + RAG
    rag_path = Path(preds_dir) / "rag.jsonl"
    if rag_path.exists():
        preds = [json.loads(l) for l in open(rag_path, encoding="utf-8")]
        study.add_stage("+ RAG", preds, gts)

    study.run_all([])  # 输出
    logger.info("消融实验完成")
