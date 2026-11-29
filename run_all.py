#!/usr/bin/env python3
"""AgriVLM 全流程 — 从数据到部署

用法：
    python run_all.py              # 全流程（data → stage0 → stage1 → stage2 → stage3 → stage4）
    python run_all.py --from stage2  # 从 stage2 开始（跳过前序）
    python run_all.py --to stage3   # 到 stage3 结束（不跑 stage4）
"""

import argparse
import subprocess
import sys
from pathlib import Path

STAGES = ["data", "stage0", "stage1", "stage2", "stage3", "stage4"]

STAGE_SCRIPTS = {
    "data": "scripts/01_collect_data.sh && scripts/02_clean_data.sh",
    "stage0": "python run_stage0.py",
    "stage1": "python run_stage1.py",
    "stage2": "python run_stage2.py",
    "stage3": "python run_stage3.py",
    "stage4": "python run_stage4.py",
}


def main():
    parser = argparse.ArgumentParser(description="AgriVLM 全流程")
    parser.add_argument("--from", dest="start", type=str, default="data", choices=STAGES)
    parser.add_argument("--to", dest="end", type=str, default="stage4", choices=STAGES)
    args = parser.parse_args()

    start_idx = STAGES.index(args.start)
    end_idx = STAGES.index(args.end)

    print(f"═══ AgriVLM 全流程: {args.start} → {args.end} ═══")

    for i, stage in enumerate(STAGES[start_idx: end_idx + 1]):
        script = STAGE_SCRIPTS[stage]
        print(f"\n{'='*50}")
        print(f"  [{i+1}/{end_idx - start_idx + 1}] {stage.upper()}")
        print(f"  命令: {script}")
        print(f"{'='*50}")

        result = subprocess.run(script, shell=True, check=True)
        if result.returncode != 0:
            print(f"\n✗ {stage} 失败 (exit={result.returncode})")
            sys.exit(1)

        print(f"✓ {stage} 完成")

    print(f"\n═══ 全流程完成 ({args.start} → {args.end}) ═══")


if __name__ == "__main__":
    main()
