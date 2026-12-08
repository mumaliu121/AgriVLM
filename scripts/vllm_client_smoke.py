#!/usr/bin/env python3
"""vLLM 后端端到端冒烟 + 延迟 P95 验证。

流程：
1. 健康探测：GET {base_url}/models（只检查已运行的 vLLM，不负责启动）
2. 端到端：设 ``AGRIVLM_BACKEND=vllm`` 调 ``get_llm().chat()``，确认 OpenAI 兼容链路可用
3. 延迟：warmup 后重复 N 次，输出 avg / P50 / P95 / max，并按目标阈值判定

本机 Windows 无原生 vLLM，请用 Docker/WSL2 启动：
    docker compose --profile vllm up -d vllm

用法：
    # Linux / WSL2（客户端只需 requests，无需 torch）
    AGRIVLM_VLLM_BASE_URL=http://localhost:8001/v1 \
        python3 scripts/vllm_client_smoke.py --repeat 20

    # 兼容旧的“单条冒烟”用法
    python scripts/vllm_client_smoke.py

退出码：0 通过；2 服务不可达；1 运行期出现失败请求
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROMPT = [
    {"role": "system", "content": "你是作物病虫害诊断专家。"},
    {
        "role": "user",
        "content": "番茄叶片黄化、叶脉间失绿，叶背有白色粉状物。请诊断并给防治建议。",
    },
]


def percentile(values: list[float], q: float) -> float:
    """最近秩法分位数，q ∈ (0, 1]。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, int(len(ordered) * q + 0.9999) - 1)
    return ordered[min(idx, len(ordered) - 1)]


def main() -> int:
    parser = argparse.ArgumentParser(description="vLLM 后端端到端冒烟 + P95 延迟")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("AGRIVLM_VLLM_BASE_URL", "http://localhost:8001/v1"),
    )
    parser.add_argument("--repeat", type=int, default=10, help="计时请求数（默认 10）")
    parser.add_argument("--warmup", type=int, default=1, help="预热请求数（不计入统计）")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--target-p95", type=float, default=5.0, help="P95 目标（秒）")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    print(f"[1/3] 健康探测 {base}/models ...", flush=True)
    import requests

    try:
        r = requests.get(f"{base}/models", timeout=10)
        r.raise_for_status()
        models = [m.get("id") for m in r.json().get("data", [])]
        print(f"  已服务模型: {models}")
    except Exception as e:
        print(f"\n[error] vLLM 不可用: {e}")
        print("  - 先启动（Linux/WSL2/Docker）：docker compose --profile vllm up -d vllm")
        print("  - 或 `python deploy/vllm/serve.py` 启动后再跑本脚本")
        return 2

    print("[2/3] 走 AGRIVLM_BACKEND=vllm 的 get_llm().chat() ...", flush=True)
    os.environ["AGRIVLM_BACKEND"] = "vllm"
    os.environ["AGRIVLM_VLLM_BASE_URL"] = base
    import importlib

    import deploy.api.inference as inf

    importlib.reload(inf)
    llm = inf.get_llm()
    print("  后端 info:", llm.info())

    for i in range(args.warmup):
        t0 = time.perf_counter()
        llm.chat(PROMPT, temperature=0.0, max_new_tokens=args.max_tokens)
        print(f"  warmup {i + 1}/{args.warmup}: {time.perf_counter() - t0:.2f}s", flush=True)

    print(f"[3/3] 计时 {args.repeat} 次（max_tokens={args.max_tokens}）...", flush=True)
    latencies: list[float] = []
    errors = 0
    last_out = ""
    for i in range(args.repeat):
        t0 = time.perf_counter()
        try:
            out = llm.chat(PROMPT, temperature=0.0, max_new_tokens=args.max_tokens)
            last_out = out
            dt = time.perf_counter() - t0
            latencies.append(dt)
            print(f"  #{i + 1:02d} {dt:6.2f}s  {out.strip()[:40]!r}", flush=True)
        except Exception as e:  # 单条失败不影响统计，但最终判失败
            errors += 1
            print(f"  #{i + 1:02d} FAILED: {e}", flush=True)

    if not latencies:
        print("\n[error] 没有任何成功请求")
        return 1

    avg = sum(latencies) / len(latencies)
    p50 = percentile(latencies, 0.50)
    p95 = percentile(latencies, 0.95)
    print(
        f"\n[延迟] n={len(latencies)} avg={avg:.2f}s "
        f"P50={p50:.2f}s P95={p95:.2f}s "
        f"min={min(latencies):.2f}s max={max(latencies):.2f}s errors={errors}"
    )
    ok = p95 <= args.target_p95 and errors == 0
    print(
        f"[判定] P95 {p95:.2f}s {'<=' if ok else '>'} 目标 {args.target_p95:.2f}s "
        f"-> {'PASS' if ok else 'FAIL'}"
    )
    if last_out:
        print(f"[样例输出] {last_out.strip()[:120]}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
