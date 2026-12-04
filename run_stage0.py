#!/usr/bin/env python3
"""Stage 0 训练入口 — 直接执行此文件运行领域预训练

用法：
    python run_stage0.py
    python run_stage0.py --data data/processed/stage0_mixed.jsonl --epochs 1
"""

import argparse
import sys
from pathlib import Path

from src.utils.logging import setup_logger, get_logger
from src.utils.seed import set_seed
from src.stage0.data_mixer import DataMixer
from src.stage0.pretrain import PretrainConfig, pretrain, evaluate_perplexity

logger = get_logger("stage0.entry")


def main():
    parser = argparse.ArgumentParser(description="AgriVLM Stage 0: 领域继续预训练")
    parser.add_argument("--data", type=str, default="data/processed/stage0_mixed.jsonl")
    parser.add_argument("--model", type=str, default="models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8, help="梯度累积步数")
    parser.add_argument("--lr", type=float, default=2.0e-5)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--output", type=str, default="checkpoints/stage0")
    parser.add_argument("--skip-mix", action="store_true", help="跳过数据混合")
    args = parser.parse_args()

    setup_logger()
    set_seed(42)

    # 1. 数据混合
    if not args.skip_mix:
        logger.info("Step 1: 混合农业文本数据...")
        mixer = DataMixer(
            text_dir=Path("data/raw/text"),
            ratios={
                "standards": 0.30,
                "manuals": 0.25,
                "papers": 0.20,
                "qa_pairs": 0.15,
                "general": 0.10,
            },
            total_tokens=300_000_000,
        )
        mixer.save(Path(args.data))

    data_path = Path(args.data)
    if not data_path.exists():
        logger.error(f"数据文件不存在: {data_path}")
        sys.exit(1)

    # 2. 配置
    config = PretrainConfig(
        model_name=args.model,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        epochs=args.epochs,
        output_dir=Path(args.output),
    )
    config.gradient_accumulation_steps = args.grad_accum

    # 3. 训练
    logger.info(f"Step 2: 开始预训练 {config.model_name}...")
    output = pretrain(config, data_path)
    logger.info(f"Stage 0 完成 → {output}")


if __name__ == "__main__":
    main()
