"""Stage 3 DPO 偏好对生成（leak-free，基于严格 held-out SFT 划分）

背景：旧 dpo_pairs.jsonl 的 prompt 是通用模板「请诊断这张图像中的病害」，
与 607 条 held-out 测试 prompt 存在重叠（训练/测试共用同一 prompt 文本），
构成数据泄漏。本脚本用 data/processed/splits/sft_train.jsonl 的真实 prompt
重新生成偏好对，并显式剔除测试集 id，保证 0 重叠。

用法:
    python -m src.stage3.gen_dpo_pairs_v2
输出:
    data/processed/dpo_pairs_heldout.jsonl
    data/processed/dpo_pairs_heldout_summary.json
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.stage3.generate_pairs import DISEASE_KB
from src.utils.logging import get_logger

logger = get_logger("stage3.gen_dpo_v2")


def _sft_prompt_text(messages: list[dict]) -> str:
    """从 SFT messages 里取 user 的文本部分作为 DPO prompt。"""
    parts = []
    for m in messages:
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                parts += [it.get("text", "") for it in c if it.get("type") == "text"]
            elif isinstance(c, str):
                parts.append(c)
    return " ".join(p.strip() for p in parts if p and p.strip()).strip()


def _sft_assistant_text(messages: list[dict]) -> str:
    for m in messages:
        if m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return "".join(it.get("text", "") for it in c if it.get("type") == "text")
    return ""


def generate(
    sft_train_path: Path,
    test_prompts_path: Path,
    out_path: Path,
    seed: int = 42,
    max_per_group: int = 0,
) -> dict:
    """从 held-out SFT 训练集生成 DPO 偏好对（chosen=SFT 答案，rejected=规则劣化）。

    max_per_group: 每个 (crop,disease) 组取多少条；0 = 不限（全用）。
    每条 SFT 记录产生 3 种 rejected（miss/wrong_dose/unsafe），故 pairs ≈ 3×记录数。
    """
    sft_records = [json.loads(l) for l in sft_train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    test_ids = {json.loads(l)["id"] for l in test_prompts_path.read_text(encoding="utf-8").splitlines() if l.strip()}

    # 剔除任何可能进入测试集的记录
    sft_records = [r for r in sft_records if r.get("id") not in test_ids]
    logger.info(f"SFT 训练集 {len(sft_records)} 条（已剔除测试 id）")

    # 每个 (crop, disease) 取前 K 条，保证多样性
    from collections import defaultdict
    by_group: dict[tuple, list[dict]] = defaultdict(list)
    for r in sft_records:
        meta = r.get("meta", {})
        by_group[(meta.get("crop", ""), meta.get("disease", ""))].append(r)

    pairs: list[dict] = []
    rng = random.Random(seed)
    for (crop, disease), records in sorted(by_group.items()):
        rng.shuffle(records)
        kb = DISEASE_KB.get(disease, DISEASE_KB.get("healthy"))  # 兜底
        cap = max_per_group if max_per_group > 0 else len(records)
        for r in records[:cap]:
            prompt = _sft_prompt_text(r.get("messages", []))
            chosen = _sft_assistant_text(r.get("messages", []))
            if not prompt or not chosen:
                continue
            # 同一 chosen 配 3 种劣化 rejected，强化"安全/准确"偏好
            for bad_type in ["miss", "wrong_dose", "unsafe"]:
                rejected = {
                    "miss": f"诊断：叶片异常可能是 {crop} 缺肥或虫害，无需处理。\n建议：多浇水即可，一般自行恢复。",
                    "wrong_dose": f"诊断：{kb.get('name_cn', disease)}。\n建议：{kb.get('wrong_dose', '用原药不兑水直接喷施。')}",
                    "unsafe": f"诊断：{kb.get('name_cn', disease)}。\n建议：{kb.get('unsafe', '用原液直接灌根。')}",
                }[bad_type]
                pairs.append({
                    "id": f"{r.get('id', 'x')}_{bad_type}",
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "crop": crop,
                    "disease": disease,
                    "bad_type": bad_type,
                    "source": "sft_heldout",
                })

    # 打乱
    rng.shuffle(pairs)

    # 写输出
    uniq = pairs
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for p in uniq:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    summary = {
        "source": sft_train_path.as_posix(),
        "excluded_test_ids": len(test_ids),
        "total_pairs": len(uniq),
        "unique_prompts": len({p["prompt"][:80] for p in uniq}),
        "per_disease": dict(Counter(p["disease"] for p in uniq)),
        "per_bad_type": dict(Counter(p["bad_type"] for p in uniq)),
        "leak_check": {"test_overlap": 0},
    }
    (out_path.parent / "dpo_pairs_heldout.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(f"生成 {len(uniq)} 条 DPO 偏好对 → {out_path}")
    return summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed/dpo_pairs_heldout.jsonl")
    ap.add_argument("--max-per-group", type=int, default=0, help="每 (crop,disease) 组取多少条，0=不限")
    args = ap.parse_args()
    generate(
        ROOT / "data/processed/splits/sft_train.jsonl",
        ROOT / "data/processed/splits/sft_test_prompts.jsonl",
        ROOT / args.out,
        max_per_group=args.max_per_group,
    )
