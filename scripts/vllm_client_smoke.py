#!/usr/bin/env python3
"""P1 验证：vLLM 后端接入 + 提速

两步：
1. 健康探测：``python deploy/vllm/serve.py --health-check``（不启动，仅探测已运行的 vLLM）
2. 端到端：设 AGRIVLM_BACKEND=vllm 后调 get_llm().chat()，确认 OpenAI 兼容路径可用。

本机（Windows）无 vLLM，此脚本会明确提示改用 Docker/WSL2 启动 vLLM；
vLLM 已可用时，本脚本走通 chat 并打印延迟。

用法:
    AGRIVLM_VLLM_BASE_URL=http://localhost:8001/v1 python scripts/vllm_client_smoke.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROMPT = [
    {"role": "system", "content": "你是作物病虫害诊断专家。"},
    {"role": "user", "content": "番茄叶片黄化、叶脉间失绿，叶背有白色粉状物。请诊断并给防治建议。"},
]


def main():
    base = os.environ.get("AGRIVLM_VLLM_BASE_URL", "http://localhost:8001/v1")
    print(f"[1/2] 健康探测 {base}/models ...", flush=True)
    import requests
    try:
        r = requests.get(f"{base.rstrip('/')}/models", timeout=5)
        r.raise_for_status()
        models = [m.get("id") for m in r.json().get("data", [])]
        print(f"  已服务模型: {models}")
    except Exception as e:
        print(f"\n[error] vLLM 不可用: {e}")
        print("  - Windows 原生无 vLLM；请在 Linux 容器内 `docker compose up vllm` 启动")
        print("  - 或 `python deploy/vllm/serve.py` 启动后再跑本脚本")
        sys.exit(2)

    print("[2/2] 走 AGRIVLM_BACKEND=vllm 的 get_llm().chat() ...", flush=True)
    os.environ["AGRIVLM_BACKEND"] = "vllm"
    import deploy.api.inference as inf
    import importlib
    importlib.reload(inf)
    from deploy.api.inference import get_llm

    llm = get_llm()
    print("  后端 info:", llm.info())
    t0 = time.perf_counter()
    out = llm.chat(PROMPT, temperature=0.0, max_new_tokens=128)
    dt = time.perf_counter() - t0
    print(f"  生成 {dt:.2f}s，输出前 120 字: {out[:120]}")
    print(f"\n✅ vLLM 后端接入通过（单条 {dt:.1f}s）")


if __name__ == "__main__":
    main()
