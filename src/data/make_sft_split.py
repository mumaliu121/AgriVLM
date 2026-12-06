"""SFT/DPO 数据分层划分（作物 × 病害），供 held-out LLM 评估使用

背景：Stage 2 SFT 在全量 6049 条上训练，Stage 3 DPO 也复用全量。
为了让 LLM 诊断指标成为“真正 held-out”结果，本脚本按 (crop, disease)
分层切出一个测试 prompt 集，SFT 训练时避开它（见 run_stage2.py --exclude）。

用法:
    python -m src.data.make_sft_split --ratio 0.1
输出:
    data/processed/splits/sft_test_prompts.jsonl   # held-out 测试 prompt
    data/processed/splits/sft_train.jsonl          # 训练子集
    data/processed/splits/sft_split_summary.json
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def make_sft_split(
    sft_path: Path,
    out_dir: Path,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict:
    records = [json.loads(l) for l in sft_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_group: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        meta = r.get("meta", {})
        group = (meta.get("crop", ""), meta.get("disease", ""))
        by_group[group].append(r)

    rng = random.Random(seed)
    train: list[dict] = []
    test: list[dict] = []
    per_group: dict[str, dict] = {}
    for group, items in sorted(by_group.items()):
        rng.shuffle(items)
        n_test = max(1, int(round(len(items) * test_ratio)))
        n_test = min(n_test, len(items))
        t_part = items[:n_test]
        tr_part = items[n_test:]
        # 训练子集保留原字段；测试 prompt 只留构造 LLM prompt 所需信息
        train.extend(tr_part)
        for r in t_part:
            user_text = ""
            for m in r.get("messages", []):
                if m.get("role") == "user":
                    c = m.get("content")
                    if isinstance(c, list):
                        user_text += " ".join(
                            it.get("text", "") for it in c if it.get("type") == "text"
                        )
                    elif isinstance(c, str):
                        user_text += c
            test.append({
                "id": r.get("id", ""),
                "crop": group[0],
                "disease": group[1],
                "prompt": user_text.strip(),
                "gold": group[1],
            })
        per_group[f"{group[0]}/{group[1]}"] = {"total": len(items), "test": n_test}

    rng.shuffle(train)
    rng.shuffle(test)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sft_test_prompts.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in test), encoding="utf-8"
    )
    (out_dir / "sft_train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train), encoding="utf-8"
    )
    summary = {
        "source": str(sft_path),
        "test_ratio": test_ratio,
        "seed": seed,
        "total": len(records),
        "train": len(train),
        "test": len(test),
        "groups": len(by_group),
        "per_group": per_group,
        "test_disease_dist": dict(Counter(r["disease"] for r in test)),
    }
    (out_dir / "sft_split_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser(description="SFT 数据分层划出 held-out 测试 prompt 集")
    ap.add_argument("--sft", type=str, default="data/processed/plant_village/sft_train.jsonl")
    ap.add_argument("--out", type=str, default="data/processed/splits")
    ap.add_argument("--ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    s = make_sft_split(Path(args.sft), Path(args.out), args.ratio, args.seed)
    print(json.dumps({k: s[k] for k in ("total", "train", "test", "groups")}, ensure_ascii=False))
    print("test_disease_dist:", json.dumps(s["test_disease_dist"], ensure_ascii=False))


if __name__ == "__main__":
    main()
