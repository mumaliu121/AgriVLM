#!/bin/bash
# 阶段 1: 数据采集
set -e
echo "▶ 数据采集..."

python -c "
from src.data.collect import DataCollector
from pathlib import Path

collector = DataCollector(Path('data/raw'))

# 1. 解析农技文本
docs = collector.ingest_text_documents()
print(f'解析文档: {len(docs)} 篇')

# 2. 构建图文对
pairs = collector.pair_image_text()
print(f'图文对: {len(pairs)}')

print('数据采集完成 → data/raw/')
"
