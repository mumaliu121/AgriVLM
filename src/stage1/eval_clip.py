"""Stage 1 检索评估：在给定图文对（如 held-out val）上计算图文检索指标

用法:
    python -m src.stage1.eval_clip --pairs data/processed/splits/clip_pairs_val.jsonl \
        --ckpt checkpoints/stage1/clip_align_final.pt

指标:
    Top-1 / Top-5 图文检索准确率、macro-F1、最易混淆类别对
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.stage1.clip_align import (
    ClipAlignConfig,
    ClipAlignModel,
    ImageTextPairDataset,
    _collate_pairs,
)

ROOT = Path(__file__).resolve().parent.parent.parent


@torch.no_grad()
def evaluate(
    pairs_path: Path,
    ckpt_path: Path,
    image_root: Path,
    batch_size: int = 64,
    device: str | None = None,
) -> dict:
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    clip_name = ckpt["clip_model"]
    ckpt_label2id: dict[str, int] = ckpt["label2id"]
    id2text_ckpt = {v: k for k, v in ckpt_label2id.items()}

    image_processor = CLIPImageProcessor.from_pretrained(clip_name)
    tokenizer = CLIPTokenizer.from_pretrained(clip_name)
    clip_full = CLIPModel.from_pretrained(clip_name, torch_dtype=torch.bfloat16).to(device)
    clip_full.eval()

    config = ClipAlignConfig(clip_model=clip_name, image_root=image_root)
    model = ClipAlignModel(clip_full, ckpt["dim"], config).to(device)
    model.image_proj.load_state_dict(ckpt["image_proj"])
    model.text_proj.load_state_dict(ckpt["text_proj"])
    model.logit_scale.data = ckpt["logit_scale"].to(device)
    model.eval()

    dataset = ImageTextPairDataset(pairs_path, image_root, image_processor.preprocess, tokenizer)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, collate_fn=_collate_pairs,
    )

    texts = list(ckpt_label2id.keys())
    tv = tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
    text_emb = model.encode_texts(tv["input_ids"].to(device), tv["attention_mask"].to(device))

    ds_id2text = {v: k for k, v in dataset.label2id.items()}
    missing = {t for t in ds_id2text.values() if t not in ckpt_label2id}
    if missing:
        raise ValueError(f"验证集包含 checkpoint 未见过的类别文本: {sorted(missing)[:3]}")

    top1 = top5 = total = 0
    y_true, y_pred = [], []
    confusions = Counter()

    for batch in loader:
        pixel_values = batch["pixel_values"].to(device, dtype=torch.bfloat16)
        ds_ids = batch["label_ids"]
        gold = torch.tensor(
            [ckpt_label2id[ds_id2text[int(i)]] for i in ds_ids], dtype=torch.long
        ).to(device)

        img_emb = model.encode_images(pixel_values)
        logits = (img_emb @ text_emb.T) * model.logit_scale.exp().clamp(max=50.0)
        ranked = logits.topk(5, dim=1).indices

        total += gold.numel()
        top1 += ranked[:, 0].eq(gold).sum().item()
        top5 += ranked.eq(gold[:, None]).any(dim=1).sum().item()

        for g, p in zip(gold.tolist(), ranked[:, 0].tolist()):
            y_true.append(g)
            y_pred.append(p)
            if g != p:
                confusions[(id2text_ckpt[g], id2text_ckpt[p])] += 1

    from sklearn.metrics import f1_score

    labels = list(range(len(texts)))
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    result = {
        "pairs": str(pairs_path),
        "checkpoint": str(ckpt_path),
        "n_samples": total,
        "classes": len(texts),
        "top1": top1 / max(total, 1),
        "top5": top5 / max(total, 1),
        "macro_f1": float(macro_f1),
        "per_class_f1": {
            texts[i]: round(float(per_class[i]), 4) for i in range(len(texts))
        },
        "top_confusions": [
            {"gold": g, "pred": p, "count": c} for (g, p), c in confusions.most_common(5)
        ],
    }
    return result


def main():
    parser = argparse.ArgumentParser(description="Stage 1 图文检索评估")
    parser.add_argument("--pairs", type=str, default="data/processed/splits/clip_pairs_val.jsonl")
    parser.add_argument("--ckpt", type=str, default="checkpoints/stage1/clip_align_final.pt")
    parser.add_argument("--image-root", type=str, default="data/raw")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", type=str, default="eval/reports/stage1_eval.json")
    args = parser.parse_args()

    result = evaluate(
        Path(args.pairs), Path(args.ckpt), Path(args.image_root), args.batch_size
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"样本: {result['n_samples']} | 类别: {result['classes']}")
    print(f"Top-1: {result['top1']:.4f} | Top-5: {result['top5']:.4f} | macro-F1: {result['macro_f1']:.4f}")
    print("最易混淆:", result["top_confusions"][:3])
    print(f"报告 → {out}")


if __name__ == "__main__":
    main()
