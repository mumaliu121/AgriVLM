#!/bin/bash
# 阶段 4: Stage 2 — 多模态 SFT (LoRA/QLoRA)
set -e
echo "▶ Stage 2: 多模态 SFT..."

python -c "
from pathlib import Path
from src.stage2.sft import SFTConfig, MultimodalSFT

config = SFTConfig(
    model_name='Qwen/Qwen2.5-VL-7B-Instruct',
    method='qlora',
    lora_r=32,
    lora_alpha=64,
    lora_dropout=0.05,
    batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=1.0e-4,
    epochs=3,
    quantization_bit=4,
    max_seq_len=4096,
)

sft = MultimodalSFT(config)
data_path = Path('data/processed/sft_train.jsonl')
print(f'SFT 数据: {data_path}')
output = sft.train(data_path, image_root=Path('data/raw/images'))
print(f'SFT 完成 → {output}')
"
