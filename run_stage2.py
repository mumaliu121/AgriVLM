#!/usr/bin/env python3
"""Stage 2 训练入口 — 多模态 SFT (LoRA/QLoRA)

用法：
    python run_stage2.py
    python run_stage2.py --model Qwen/Qwen2.5-1.5B-Instruct --epochs 2
"""

import argparse
import os
import sys
from pathlib import Path

from src.utils.logging import setup_logger, get_logger
from src.utils.seed import set_seed
from src.stage2.sft import SFTConfig, train

logger = get_logger("stage2.entry")


def main():
    parser = argparse.ArgumentParser(description="AgriVLM Stage 2: 多模态 SFT")
    parser.add_argument("--data", type=str, default="data/processed/plant_village/sft_train.jsonl")
    parser.add_argument("--image-root", type=str, default="data/raw/images")
    parser.add_argument("--model", type=str, default="models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--method", type=str, default="qlora", choices=["lora", "qlora"])
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--bs", type=int, default=1)
    parser.add_argument("--ga", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--output", type=str, default="checkpoints/stage2")
    parser.add_argument("--exclude", type=str, default="",
                        help="held-out 测试 prompt 集 (sft_test_prompts.jsonl)；训练时剔除其中 id")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="DataLoader 进程数，0 表示主进程")
    parser.add_argument("--max-steps", type=int, default=0,
                        help=">0 时只跑指定步数（冒烟/测速）")
    args = parser.parse_args()

    # Windows GPU 碎片优化
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
        batch_size=args.bs,
        gradient_accumulation_steps=args.ga,
        max_seq_len=args.seq_len,
        output_dir=Path(args.output),
        num_workers=args.num_workers,
        max_steps=args.max_steps,
    )

    exclude_path = Path(args.exclude) if args.exclude else None
    if exclude_path and not exclude_path.exists():
        logger.warning(f"exclude 文件不存在: {exclude_path}（将使用全量数据）")
        exclude_path = None

    logger.info(f"配置: bs={args.bs}, ga={args.ga}, seq={args.seq_len}, r={args.lora_r}"
                + (f", exclude={args.exclude}" if exclude_path else ""))
    logger.info(f"开始 SFT: {config.model_name} ({config.method})")
    output = train(config, data_path, exclude_path)
    logger.info(f"Stage 2 完成 → {output}")


if __name__ == "__main__":
    main()
