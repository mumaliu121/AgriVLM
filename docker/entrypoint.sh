# ── Docker 入口脚本
# 用法：docker run agrivlm [stage0|stage1|stage2|stage3|stage4|serve|test]

#!/bin/bash
set -e

STAGE="${1:-serve}"

echo "========================================="
echo "  AgriVLM — 启动阶段: ${STAGE}"
echo "========================================="

# 初始化数据目录
mkdir -p data/raw/{images,text,image_text_pairs} \
         data/processed \
         checkpoints \
         logs \
         eval/reports

# DVC: 拉取数据（如果 DVC 有数据）
if [ -d ".dvc" ]; then
    echo "▶ DVC: 拉取数据..."
    dvc pull || echo "⚠ DVC pull 失败（数据可能尚未上传）"
fi

case "${STAGE}" in
    stage0)
        echo "▶ Stage 0: 领域继续预训练"
        bash scripts/03_stage0_pretrain.sh
        ;;
    stage1)
        echo "▶ Stage 1: CLIP 图文对齐"
        bash scripts/04_stage1_clip.sh
        ;;
    stage2)
        echo "▶ Stage 2: 多模态 SFT (LoRA/QLoRA)"
        bash scripts/05_stage2_sft.sh
        ;;
    stage3)
        echo "▶ Stage 3: DPO/ORPO 偏好对齐"
        bash scripts/06_stage3_dpo.sh
        ;;
    stage4)
        echo "▶ Stage 4: RAG + Prompt + 评估"
        bash scripts/07_stage4_rag.sh
        ;;
    data)
        echo "▶ 数据工程: 采集 + 清洗 + 格式转换"
        bash scripts/01_collect_data.sh
        bash scripts/02_clean_data.sh
        ;;
    all)
        echo "▶ 全流程: data → stage0 → stage1 → stage2 → stage3 → stage4"
        bash scripts/01_collect_data.sh
        bash scripts/02_clean_data.sh
        bash scripts/03_stage0_pretrain.sh
        bash scripts/04_stage1_clip.sh
        bash scripts/05_stage2_sft.sh
        bash scripts/06_stage3_dpo.sh
        bash scripts/07_stage4_rag.sh
        ;;
    serve)
        echo "▶ 启动 API 服务 (FastAPI + vLLM)"
        python -m uvicorn deploy.api.main:app --host 0.0.0.0 --port 8000
        ;;
    test)
        echo "▶ 运行测试"
        python -m pytest tests/ -v
        ;;
    *)
        echo "未知阶段: ${STAGE}"
        echo "可用阶段: data | stage0 | stage1 | stage2 | stage3 | stage4 | all | serve | test"
        exit 1
        ;;
esac
