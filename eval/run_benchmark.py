"""一键跑完整评估矩阵"""

import argparse
import json
from pathlib import Path

from src.stage4.eval_full import FullEvaluator
from src.utils.logging import setup_logger, get_logger

logger = get_logger("eval.run_benchmark")


def main():
    parser = argparse.ArgumentParser(description="AgriVLM 完整评估")
    parser.add_argument("--preds", type=str, required=True, help="模型预测 JSONL")
    parser.add_argument("--gts", type=str, required=True, help="标注 JSONL")
    parser.add_argument("--output", type=str, default="eval/reports/benchmark.json")
    args = parser.parse_args()

    setup_logger()

    # 加载数据
    preds = [json.loads(l) for l in open(args.preds, encoding="utf-8")]
    gts = [json.loads(l) for l in open(args.gts, encoding="utf-8")]

    evaluator = FullEvaluator()
    results = evaluator.run_full_eval(preds, gts)

    # 打印摘要
    print("\n" + "=" * 50)
    print("  评估结果摘要")
    print("=" * 50)
    for k, v in results.items():
        if isinstance(v, dict):
            print(f"\n[{k}]")
            for k2, v2 in v.items():
                print(f"  {k2}: {v2}")
        else:
            print(f"  {k}: {v}")

    # 保存
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\n完整报告 → {out}")


if __name__ == "__main__":
    main()
