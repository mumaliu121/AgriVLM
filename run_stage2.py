#!/usr/bin/env python3
"""Stage 2 训练入口 — 多模态 SFT (LoRA/QLoRA)

用法：
    python run_stage2.py
    python run_stage2.py --model checkpoints/stage1/clip_aligned --data data/processed/sft_train.jsonl
"""

import argparse
import sys
from pathlib import Path

from src.utils.logging import setup_logger, get_logger
from src.utils.seed import set_seed
from src.stage2.sft import SFTConfig, MultimodalSFT

logger = get_logger("stage2.entry")


def main():
    parser = argparse.ArgumentParser(description="AgriVLM Stage 2: 多模态 SFT")
    parser.add_argument("--data", type=str, default="data/processed/sft_train.jsonl")
    parser.add_argument("--image-root", type=str, default="data/raw/images")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--method", type=str, default="qlora", choices=["lora", "qlora"])
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--output", type=str, default="checkpoints/stage2")
    args = parser.parse_args()

    setup_logger()
    set_seed(42)

    data_path = Path(args.data)
    if not data_path.exists():
        logger.error(f"SFT 数据文件不存在: {data_path}")
        sys.exit(1)

    config = SFTConfig(
        model_name=args.model,
        method=args.method,
        lora_r=args.lora_r,
        epochs=args.epochs,
        learning_rate=args.lr,
        output_dir=Path(args.output),
    )

    sft = MultimodalSFT(config)
    logger.info(f"开始 SFT: {config.model_name} ({config.method})")
    output = sft.train(data_path, image_root=Path(args.image_root))
    logger.info(f"Stage 2 完成 → {output}")


if __name__ == "__main__":
    main()
