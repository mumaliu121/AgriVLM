#!/bin/bash
# 阶段 1: 数据清洗
set -e
echo "▶ 数据清洗..."

python -c "
from src.data.clean import ImageCleaner, TextCleaner, PairCleaner
from pathlib import Path
import json

# 1. 图像清洗
image_dir = Path('data/raw/images/plant_village')
if image_dir.exists():
    cleaner = ImageCleaner(target_size=512)
    results = cleaner.clean_batch(image_dir)
    n_valid = sum(1 for r in results if r['valid'])
    print(f'图像清洗: {n_valid}/{len(results)} 有效')

    # 保存清洗结果
    meta = Path('data/processed/image_meta.jsonl')
    meta.parent.mkdir(parents=True, exist_ok=True)
    with open(meta, 'w') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

# 2. 文本清洗
text_dir = Path('data/raw/text/standards')
if text_dir.exists():
    tcleaner = TextCleaner(chunk_size=512, chunk_overlap=64)
    print(f'文本分块准备就绪')

print('数据清洗完成 → data/processed/')
"
