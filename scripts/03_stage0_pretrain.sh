#!/bin/bash
# 阶段 2: Stage 0 — 领域继续预训练
set -e
echo "▶ Stage 0: 领域继续预训练..."

python -c "
from pathlib import Path
from src.stage0.data_mixer import DataMixer
from src.stage0.pretrain import PretrainConfig, pretrain, evaluate_perplexity

# 1. 数据混合
mixer = DataMixer(
    text_dir=Path('data/raw/text'),
    ratios={
        'standards': 0.30,
        'manuals': 0.25,
        'papers': 0.20,
        'qa_pairs': 0.15,
        'general': 0.10,
    },
    total_tokens=300_000_000,
)
mixer.save(Path('data/processed/stage0_mixed.jsonl'))

# 2. 预训练
config = PretrainConfig(
    model_name='Qwen/Qwen2.5-1.5B',
    seq_len=2048,
    batch_size=8,
    learning_rate=2.0e-5,
    epochs=1,
)
print('开始预训练...')
output = pretrain(config, Path('data/processed/stage0_mixed.jsonl'))
print(f'预训练完成 → {output}')
"
