"""Stage 1 图文对过滤（DVC pipeline: filter_pairs）

基于 CLIP 相似度过滤低质量图文对。
"""

import json
from pathlib import Path


def main():
    raw_path = Path("data/processed/clip_pairs_raw.jsonl")
    out_path = Path("data/processed/clip_pairs.jsonl")
    stats_path = Path("data/processed/pair_stats.json")

    if not raw_path.exists():
        print(f"⚠ 原始图文对不存在: {raw_path}")
        print("请先运行 collect 和 clean 阶段")
        return

    pairs = [json.loads(l) for l in open(raw_path, encoding="utf-8")]
    print(f"原始图文对: {len(pairs)}")

    # 如果有 CLIP 分数，直接过滤
    if "clip_score" in pairs[0]:
        threshold = 0.20
        filtered = [p for p in pairs if p["clip_score"] >= threshold]
        print(f"CLIP 相似度 ≥ {threshold}: {len(filtered)}/{len(pairs)}")
    else:
        # 没有预计算分数，保留全部
        filtered = pairs
        print("⚠ 无 CLIP 分数，保留全部图文对")

    # 保存
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for p in filtered:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    stats = {
        "total_raw": len(pairs),
        "total_filtered": len(filtered),
        "threshold": 0.20,
    }
    stats_path.write_text(json.dumps(stats, indent=2))
    print(f"过滤结果 → {out_path} ({len(filtered)} 对)")


if __name__ == "__main__":
    main()
