# AgriVLM API 镜像（Linux + CUDA，基础镜像使用本地已有的 python:3.11-slim）
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/workspace/hf_cache \
    TOKENIZERS_PARALLELISM=false

# opencv/PIL 运行时依赖 + 健康检查工具
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements-docker.txt /workspace/
RUN pip install --upgrade pip && pip install -r requirements-docker.txt

# 固定 transformers 到项目验证过的版本：5.26 会尝试 JIT 编译 rotary kernel（镜像内无 C 编译器）
RUN pip install --no-cache-dir "transformers==5.17.0"

# 只复制运行所需代码（数据/权重通过 volume 挂载）
COPY src/ /workspace/src/
COPY config/ /workspace/config/
COPY deploy/ /workspace/deploy/
COPY scripts/ /workspace/scripts/
COPY eval/ /workspace/eval/
COPY tests/ /workspace/tests/
COPY *.py /workspace/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["python", "-m", "deploy.api.serve", "--host", "0.0.0.0", "--port", "8000"]
