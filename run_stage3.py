#!/usr/bin/env python3
"""Stage 3 训练入口 — DPO/ORPO 偏好对齐

用法：
    python run_stage3.py
    python run_stage3.py --method dpo --data data/processed/dpo_pairs.jsonl
"""

import argparse
import sys
from pathlib import Path

from src.utils.logging import setup_logger, get_logger
from src.utils.seed import set_seed

logger = get_logger("stage3.entry")


def main():
    parser = argparse.ArgumentParser(description="AgriVLM Stage 3: 偏好对齐")
    parser.add_argument("--method", type=str, default="dpo", choices=["dpo", "orpo"])
    parser.add_argument("--data", type=str, default="data/processed/dpo_pairs.jsonl")
    parser.add_argument("--model", type=str, default="checkpoints/stage2/final")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5.0e-6)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--output", type=str, default="checkpoints/stage3")
    args = parser.parse_args()

    setup_logger()
    set_seed(42)

    data_path = Path(args.data)
    if not data_path.exists():
        logger.error(f"偏好数据文件不存在: {data_path}")
        sys.exit(1)

    if args.method == "dpo":
        from src.stage3.dpo import DPOConfig, DPOTrainer
        config = DPOConfig(
            model_name=args.model,
            base_model="models/Qwen2.5-1.5B-Instruct",
            beta=args.beta,
            learning_rate=args.lr,
            epochs=args.epochs,
            output_dir=Path(args.output),
        )
        trainer = DPOTrainer(config)
    else:
        from src.stage3.orpo import ORPOConfig, ORPOTrainer
        config = ORPOConfig(
            model_name=args.model,
            beta=args.beta,
            learning_rate=args.lr,
            epochs=args.epochs,
            output_dir=Path(args.output),
        )
        trainer = ORPOTrainer(config)

    logger.info(f"开始 {args.method.upper()} 训练: {args.model}")
    output = trainer.train(data_path)
    logger.info(f"Stage 3 完成 → {output}")


if __name__ == "__main__":
    main()
