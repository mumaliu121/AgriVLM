#!/bin/bash
# 环境初始化
set -e

echo "═══════════════════════════════════════"
echo "  AgriVLM 环境初始化"
echo "═══════════════════════════════════════"

# 创建目录结构
mkdir -p data/raw/{images,text,image_text_pairs} \
         data/processed \
         checkpoints \
         logs \
         eval/reports \
         hf_cache

# 安装依赖
pip install -r requirements.txt

# 设置 HuggingFace 缓存目录
export HF_HOME="$PWD/hf_cache"
export TRANSFORMERS_CACHE="$PWD/hf_cache"

echo "✔ 目录结构创建完成"
echo "✔ 依赖安装完成"
echo ""
echo "下一步: bash scripts/01_collect_data.sh"
