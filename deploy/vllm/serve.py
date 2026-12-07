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
    parser.add_argument("--model", default="checkpoints/merged_agrivlm_heldout")
    parser.add_argument("--served-name", default="agrivlm")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--tensor-parallel", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--health-check", action="store_true",
                        help="不启动服务，仅探测运行中的 vLLM（GET /v1/models）")
    args = parser.parse_args()

    # 健康探测模式：用于在已启动的 vLLM 上验证连通性
    if args.health_check:
        import requests
        url = f"http://{args.host if args.host != '0.0.0.0' else '127.0.0.1'}:{args.port}/v1/models"
        try:
            r = requests.get(url, timeout=5)
            r.raise_for_status()
            models = [m.get("id") for m in r.json().get("data", [])]
            print(f"[ok] vLLM 已运行: {url}\n  已服务模型: {models}")
            return
        except Exception as e:
            print(f"[error] 无法连接 vLLM {url}: {e}")
            sys.exit(1)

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
