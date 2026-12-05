#!/usr/bin/env python3
"""vLLM OpenAI 兼容推理服务启动脚本（Linux + CUDA）

前置条件：
- 已安装 vLLM（Windows 原生不支持，请用 WSL2 / Linux）
- 已合并完整权重：python scripts/merge_adapters.py

用法:
    python deploy/vllm/serve.py
    python deploy/vllm/serve.py --model checkpoints/merged_agrivlm --port 8001

说明：
- 6GB 显存建议 --gpu-memory-utilization 0.85 --max-model-len 2048；
- 不要用 fp8（Ampere 架构如 RTX 3060 不支持），默认 bfloat16；
- 启动后是 OpenAI 兼容接口，可被 deploy/api 或任意客户端调用。
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description="AgriVLM vLLM 服务")
    parser.add_argument("--model", default="checkpoints/merged_agrivlm")
    parser.add_argument("--served-name", default="agrivlm")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--tensor-parallel", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()

    if importlib.util.find_spec("vllm") is None:
        print(
            "[error] 当前环境未安装 vLLM。\n"
            "  - Windows 原生不支持 vLLM，请使用 WSL2 / Linux，或改用本地服务：\n"
            "      python -m deploy.api.serve\n"
            "  - Linux 安装：pip install vllm",
            file=sys.stderr,
        )
        sys.exit(2)

    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model", args.model,
        "--served-model-name", args.served_name,
        "--host", args.host,
        "--port", str(args.port),
        "--tensor-parallel-size", str(args.tensor_parallel),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--max-model-len", str(args.max_model_len),
        "--dtype", args.dtype,
    ]
    print("[info] 启动 vLLM:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()
