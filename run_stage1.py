#!/usr/bin/env python3
"""Stage 1 训练入口 — CLIP 图文对比对齐

用法：
    python run_stage1.py
    python run_stage1.py --max-samples 2000 --epochs 1        # 冒烟
    python run_stage1.py --epochs 3 --batch-size 64           # 全量
"""

import argparse
import sys
from pathlib import Path

from src.utils.logging import setup_logger, get_logger
from src.utils.seed import set_seed
from src.stage1.clip_align import ClipAlignConfig, train_clip_alignment

logger = get_logger("stage1.entry")


def main():
    parser = argparse.ArgumentParser(description="AgriVLM Stage 1: CLIP 图文对比对齐")
    parser.add_argument("--pairs", type=str, default="data/processed/plant_village/clip_pairs.jsonl")
    parser.add_argument(
        "--image-root", type=str, default="data/raw",
        help="图像根目录；clip_pairs 的 image 字段相对它（默认 data/raw）",
    )
    parser.add_argument("--model", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--max-samples", type=int, default=0,
                        help="0 = 全量；冒烟可设 2000")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader 进程数（Windows 建议 0）")
    parser.add_argument("--eval-samples", type=int, default=1000, help="训练后检索评估样本数")
    parser.add_argument("--output", type=str, default="checkpoints/stage1")
    args = parser.parse_args()

    setup_logger()
    set_seed(42)

    pairs_path = Path(args.pairs)
    if not pairs_path.exists():
        logger.error(f"图文对文件不存在: {pairs_path}")
        sys.exit(1)

    config = ClipAlignConfig(
        clip_model=args.model,
        pairs_path=pairs_path,
        image_root=Path(args.image_root),
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        max_samples=args.max_samples if args.max_samples > 0 else None,
        num_workers=args.num_workers,
        eval_samples=args.eval_samples,
        output_dir=Path(args.output),
    )

    logger.info(
        f"开始 CLIP 对齐: {config.clip_model}, bs={config.batch_size}, "
        f"{config.epochs} epochs, 图像根={config.image_root}"
    )
    output = train_clip_alignment(config)
    logger.info(f"Stage 1 完成 → {output}")


if __name__ == "__main__":
    main()
