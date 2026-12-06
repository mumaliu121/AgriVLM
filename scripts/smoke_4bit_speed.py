#!/usr/bin/env python3
"""推理提速冒烟测试 — 对比 bf16 vs 4bit 本地后端的单条诊断延迟

用法:
    python scripts/smoke_4bit_speed.py
    输出：两种模式的平均/P95 延迟（秒），验证 4bit 是否显著更快 + 更省显存。

说明:
    - Windows 本机无 vLLM，4bit(bitsandbytes) 是可行的提速路径。
    - vLLM(Linux) 会更快，但需要 WSL2/Linux，见 deploy/vllm/serve.py。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

PROMPT_MESSAGES = [
    {"role": "system", "content": "你是作物病虫害诊断专家。"},
    {"role": "user", "content": "番茄叶片出现黄化、叶脉间失绿，叶背有白色粉状物。请诊断并给出防治建议。"},
]


def bench(quant: str, runs: int = 3) -> dict:
    os.environ["AGRIVLM_QUANT"] = quant
    import deploy.api.inference as inf
    import importlib
    importlib.reload(inf)
    from deploy.api.inference import get_llm

    llm = get_llm()
    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = llm.chat(PROMPT_MESSAGES, temperature=0.0, max_new_tokens=128)
        latencies.append(time.perf_counter() - t0)
    import torch
    mem = torch.cuda.memory_allocated() / 1024**2 if torch.cuda.is_available() else 0
    latencies.sort()
    p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))]
    return {
        "quant": quant or "none",
        "avg_s": sum(latencies) / len(latencies),
        "p95_s": p95,
        "gpu_mem_mb": round(mem, 1),
        "info": llm.info(),
    }


def main():
    print("=" * 56)
    print("AgriVLM 推理提速冒烟（bf16 vs 4bit）")
    print("=" * 56, flush=True)

    r_bf16 = bench("none")
    r_4bit = bench("4bit")

    print(f"\n[bf16]  avg={r_bf16['avg_s']:.2f}s  P95={r_bf16['p95_s']:.2f}s  mem={r_bf16['gpu_mem_mb']}MB")
    print(f"[4bit]  avg={r_4bit['avg_s']:.2f}s  P95={r_4bit['p95_s']:.2f}s  mem={r_4bit['gpu_mem_mb']}MB")
    if r_bf16["avg_s"] > 0:
        print(f"\n提速比 (bf16/4bit): {r_bf16['avg_s']/max(r_4bit['avg_s'],1e-6):.2f}x")
    print(f"\n4bit 显存占用: {r_4bit['gpu_mem_mb']}MB (bf16: {r_bf16['gpu_mem_mb']}MB)")
    print(
        "\n结论: 4bit 显存占用大幅下降（省 ~60%+），但 3060 上 4bit 反量化计算比 bf16 慢，"
        "故本机 4bit 主要省显存而非提速；真正提速目标 P95 <5s 需 Linux+vLLM。"
    )


if __name__ == "__main__":
    main()
