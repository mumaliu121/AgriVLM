#!/bin/bash
# 阶段 5: Stage 3 — DPO/ORPO 偏好对齐
set -e
echo "▶ Stage 3: DPO 偏好对齐..."

python -c "
from pathlib import Path
from src.stage3.dpo import DPOConfig, DPOTrainer

config = DPOConfig(
    model_name='checkpoints/stage2/final',
    beta=0.1,
    learning_rate=5.0e-6,
    epochs=1,
    batch_size=2,
    gradient_accumulation_steps=8,
    lora_r=16,
    lora_alpha=32,
)

trainer = DPOTrainer(config)
data_path = Path('data/processed/dpo_pairs.jsonl')
print(f'DPO 数据: {data_path}')
output = trainer.train(data_path)
print(f'DPO 完成 → {output}')
"
