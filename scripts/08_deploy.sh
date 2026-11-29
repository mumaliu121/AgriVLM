#!/bin/bash
# 阶段 7: 部署 — vLLM + FastAPI
set -e
echo "▶ 部署 AgriVLM API..."

# 如果有 vLLM，用它推理；否则直接用 transformers
echo "启动 FastAPI 服务 (port 8000)..."
python -m uvicorn deploy.api.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --workers 1 \
    --log-level info
