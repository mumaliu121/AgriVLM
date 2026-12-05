"""按类别分层划分训练/验证集（Stage 1 图文对）

用法:
    python -m src.data.make_split
    python -m src.data.make_split --ratio 0.1 --seed 42

输出:
    data/processed/splits/clip_pairs_train.jsonl
    data/processed/splits/clip_pairs_val.jsonl
    data/processed/splits/split_summary.json
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def make_split(
    pairs_path: Path,
    out_dir: Path,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict:
    pairs = [json.loads(line) for line in pairs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not pairs:
        raise ValueError(f"empty pairs file: {pairs_path}")

    by_class: dict[str, list[dict]] = defaultdict(list)
    for p in pairs:
        by_class[p["text"]].append(p)

    rng = random.Random(seed)
    train, val = [], []
    for text, items in sorted(by_class.items()):
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio)))
        vel = items[:n_val]
        trn = items[n_val:]
        val.extend(vel)
        train.extend(trn)

    rng.shuffle(train)
    rng.shuffle(val)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("clip_pairs_train.jsonl", train), ("clip_pairs_val.jsonl", val)):
        path = out_dir / name
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )

    summary = {
        "source": str(pairs_path),
        "val_ratio": val_ratio,
        "seed": seed,
        "total": len(pairs),
        "train": len(train),
        "val": len(val),
        "classes": len(by_class),
        "per_class": {
            text: {"total": len(items), "val": max(1, int(round(len(items) * val_ratio)))}
            for text, items in sorted(by_class.items())
        },
        "val_disease_dist": dict(Counter(p["disease"] for p in val)),
    }
    (out_dir / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="分层划分 CLIP 图文对")
    parser.add_argument("--pairs", type=str, default="data/processed/plant_village/clip_pairs.jsonl")
    parser.add_argument("--out", type=str, default="data/processed/splits")
    parser.add_argument("--ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = make_split(Path(args.pairs), Path(args.out), args.ratio, args.seed)
    print(json.dumps({k: summary[k] for k in ("total", "train", "val", "classes")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
