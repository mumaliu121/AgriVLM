#!/usr/bin/env python3
"""Stage 4 入口 — RAG 索引构建 + 多样化评估

用法：
    python run_stage4.py
    python run_stage4.py --eval-n 50
"""

import argparse
import sys
from pathlib import Path

from src.utils.logging import setup_logger, get_logger

logger = get_logger("stage4.entry")


def main():
    parser = argparse.ArgumentParser(description="AgriVLM Stage 4: RAG + 评估")
    parser.add_argument("--kb", type=str, default="data/raw/text/knowledge_base")
    parser.add_argument("--eval-n", type=int, default=50, help="多样化评估样本数")
    args = parser.parse_args()

    setup_logger()

    # 1. 构建 RAG 索引
    kb_dir = Path(args.kb)
    if kb_dir.exists():
        logger.info(f"构建知识库索引: {kb_dir}")
        from src.stage4.build_rag_index import build_index
        index_path = Path("checkpoints/stage4/knowledge_index")
        build_index(kb_dir, index_path)
    else:
        logger.warning(f"知识库目录不存在: {kb_dir}")

    # 2. 多样化评估（基座 + SFT + DPO 组合诊断）
    from src.stage4.eval_diverse import main as eval_diverse_main
    sys.argv = ["eval_diverse", "--n", str(args.eval_n)]
    eval_diverse_main(n_samples=args.eval_n)

    logger.info("Stage 4 完成")


if __name__ == "__main__":
    main()
