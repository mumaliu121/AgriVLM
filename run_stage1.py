#!/usr/bin/env python3
"""Stage 1 训练入口 — CLIP 图文对比对齐

用法：
    python run_stage1.py
    python run_stage1.py --pairs data/processed/clip_pairs.jsonl --epochs 10
"""

import argparse
import sys
from pathlib import Path

from src.utils.logging import setup_logger, get_logger
from src.utils.seed import set_seed
from src.stage1.clip_align import ClipAlignConfig, train_clip_alignment

logger = get_logger("stage1.entry")


def main():
    parser = argparse.ArgumentParser(description="AgriVLM Stage 1: CLIP 图文对齐")
    parser.add_argument("--pairs", type=str, default="data/processed/clip_pairs.jsonl")
    parser.add_argument("--image-root", type=str, default="data/raw/images/plant_village")
    parser.add_argument("--model", type=str, default="siglip-so400m-patch14-384")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1.0e-5)
    parser.add_argument("--output", type=str, default="checkpoints/stage1")
    args = parser.parse_args()

    setup_logger()
    set_seed(42)

    pairs_path = Path(args.pairs)
    image_root = Path(args.image_root)

    if not pairs_path.exists():
        logger.error(f"图文对文件不存在: {pairs_path}")
        logger.info("请先运行 scripts/01_collect_data.sh 采集数据")
        sys.exit(1)

    config = ClipAlignConfig(
        image_model=args.model,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        output_dir=Path(args.output),
    )

    logger.info(f"开始 CLIP 对齐: {config.image_model}, bs={config.batch_size}, {config.epochs} epochs")
    output = train_clip_alignment(config, pairs_path, image_root)
    logger.info(f"Stage 1 完成 → {output}")


if __name__ == "__main__":
    main()
