#!/usr/bin/env python3
"""Stage 4 入口 — RAG 索引构建 + 完整评估

用法：
    python run_stage4.py
    python run_stage4.py --kb data/raw/text/knowledge_base --preds eval/reports/predictions.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

from src.utils.logging import setup_logger, get_logger

logger = get_logger("stage4.entry")


def main():
    parser = argparse.ArgumentParser(description="AgriVLM Stage 4: RAG + 评估")
    parser.add_argument("--kb", type=str, default="data/raw/text/knowledge_base")
    parser.add_argument("--preds", type=str, default="eval/reports/predictions.jsonl")
    parser.add_argument("--gts", type=str, default="data/processed/test_with_gt.jsonl")
    parser.add_argument("--output", type=str, default="eval/reports/stage4_eval.json")
    args = parser.parse_args()

    setup_logger()

    # 1. 构建 RAG 索引
    from src.stage4.rag import AgriRAG
    kb_dir = Path(args.kb)
    if kb_dir.exists():
        logger.info(f"构建知识库索引: {kb_dir}")
        knowledge_docs = []
        for f in kb_dir.glob("*.jsonl"):
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    knowledge_docs.append(json.loads(line))

        if knowledge_docs:
            rag = AgriRAG(index_path=Path("checkpoints/stage4/knowledge_index"))
            rag.build_index(knowledge_docs)
            logger.info(f"索引完成: {len(knowledge_docs)} 文档")
        else:
            logger.warning("知识库为空，跳过索引构建")
    else:
        logger.warning(f"知识库目录不存在: {kb_dir}")

    # 2. 完整评估
    preds_path = Path(args.preds)
    gts_path = Path(args.gts)

    if preds_path.exists() and gts_path.exists():
        from src.stage4.eval_full import FullEvaluator

        preds = [json.loads(l) for l in open(preds_path, encoding="utf-8")]
        gts = [json.loads(l) for l in open(gts_path, encoding="utf-8")]

        evaluator = FullEvaluator(report_dir=Path("eval/reports"))
        results = evaluator.run_full_eval(preds, gts)
        logger.info(f"评估结果: {json.dumps(results, ensure_ascii=False)}")

        # 保存
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2))
        logger.info(f"评估报告 → {out}")
    else:
        logger.warning(f"预测或标注文件缺失，跳过评估 (preds={preds_path}, gts={gts_path})")

    logger.info("Stage 4 完成")


if __name__ == "__main__":
    main()
