#!/bin/bash
# 阶段 3: Stage 1 — CLIP 图文对齐
set -e
echo "▶ Stage 1: CLIP 图文对齐..."

python -c "
from pathlib import Path
from src.stage1.clip_align import ClipAlignConfig, train_clip_alignment
from src.stage1.eval_retrieval import RetrievalEvaluator

# 1. 配置
config = ClipAlignConfig(
    image_model='siglip-so400m-patch14-384',
    batch_size=256,
    learning_rate=1.0e-5,
    epochs=20,
    temperature_init=0.07,
)

# 2. 训练
pairs_path = Path('data/processed/clip_pairs.jsonl')
image_root = Path('data/raw/images/plant_village')
print(f'开始 CLIP 对齐: {pairs_path.name}, {config.epochs} epochs')
output = train_clip_alignment(config, pairs_path, image_root)
print(f'CLIP 对齐完成 → {output}')
"
