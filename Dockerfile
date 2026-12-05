# ── GPU 构建镜像（训练 + 推理）
FROM nvidia/cuda:12.4.1-cudnn8-runtime-ubuntu22.04

# 基础
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV HF_HOME=/workspace/hf_cache
ENV TRANSFORMERS_CACHE=/workspace/hf_cache
ENV TOKENIZERS_PARALLELISM=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-venv \
    python3-pip \
    git \
    wget \
    curl \
    exiftool \
    libglib2.0-0 \
    libgl1-mesa-glx \
    libgstreamer-plugins1.0-0 \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# 虚拟环境
RUN python3.10 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# PyTorch + 依赖
COPY requirements.txt /workspace/
RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 \
    && pip install --no-cache-dir -r /workspace/requirements.txt \
    || pip install --no-cache-dir \
        "transformers>=4.40.0" \
        "peft>=0.10.0" \
        "accelerate>=0.28.0" \
        "bitsandbytes>=0.43.0" \
        "trl>=0.8.0" \
        "datasets>=2.16.0" \
        "tokenizers>=0.15.0" \
        "vllm>=0.5.0" \
        "fastapi>=0.109.0" \
        "uvicorn[standard]>=0.29.0" \
        "redis>=5.0.0" \
        "pillow>=10.0.0" \
        "opencv-python-headless>=4.8.0" \
        "timm>=0.9.0" \
        "open-clip-torch>=2.23.0" \
        "faiss-cpu>=1.7.0" \
        "sentence-transformers>=3.0.0" \
        "scikit-learn>=1.4.0" \
        "numpy>=1.24.0" \
        "pandas>=2.1.0" \
        "matplotlib>=3.8.0" \
        "loguru>=0.7.0" \
        "pydantic>=2.5.0" \
        "pyyaml>=6.0" \
        "rich>=13.0.0" \
        "tqdm>=4.66.0" \
        "wandb>=0.16.0" \
        "phash>=1.1" \
        "tokenizers>=0.15.0"

# 工作目录
WORKDIR /workspace

# 拷贝项目
COPY src/ /workspace/src/
COPY config/ /workspace/config/
COPY scripts/ /workspace/scripts/
COPY eval/ /workspace/eval/
COPY deploy/ /workspace/deploy/
COPY tests/ /workspace/tests/
COPY *.py /workspace/
COPY .dvc/ /workspace/.dvc/
COPY dvc.yaml /workspace/
COPY .dvcignore /workspace/

# 初始化 DVC（在容器内）
RUN cd /workspace && dvc init --quiet || true \
    && dvc remote add -d local_remote /workspace/.dvc/cache \
    && dvc config core.autostage false

# 启动脚本（默认跑 API 服务）
COPY docker/entrypoint.sh /workspace/entrypoint.sh
RUN chmod +x /workspace/entrypoint.sh /workspace/scripts/*.sh

ENTRYPOINT ["/workspace/entrypoint.sh"]
CMD ["serve"]
