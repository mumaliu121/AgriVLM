"""Stage 1: CLIP 式图文对比对齐（可落地版本）

目标：让农业图像与农业文本共享语义空间。

方案：
- 冻结 CLIP ViT-B/32 双塔（bf16 推理），只训练两个 512-d 投影头 + 可学习温度。
- 损失：多正样本对称 InfoNCE。同一类别（同一句文本）的样本互为正确匹配，
  避免把同类图片当作负样本（PlantVillage 每类有上千张图，普通对角线 InfoNCE 会冲突）。
- 显存：RTX 3060 6GB 可跑（双塔冻结 + 无梯度，实测 < 2GB）。

数据约定：
- clip_pairs.jsonl 的 ``image`` 字段相对 ``data/raw/``，
  即 ``data/raw/images/plant_village/raw/color/...``。
  这里会自动探测正确的根目录，并在缺失率过高时直接报错，避免"全是黑图还静默训练"。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset


# ──────────────────────────────────────────────
# 数据
# ──────────────────────────────────────────────


def resolve_image_root(image_root: Path, first_image: str) -> Path:
    """探测 image 字段的正确根目录。

    clip_pairs 里的路径形如 ``images/plant_village/raw/color/...``，
    而配置里常写成 ``data/raw/images/plant_village`` 或 ``data/raw``，
    两种都存在过，这里统一兼容。
    """
    candidates = [image_root, image_root.parent, Path("data/raw")]
    for cand in candidates:
        if (cand / first_image).exists():
            return cand
    return image_root


class ImageTextPairDataset(Dataset):
    """图文对数据集：返回预处理后的像素张量 + token id / mask + 类别 id。"""

    def __init__(
        self,
        pairs_path: Path,
        image_root: Path,
        image_preprocess,
        text_tokenizer,
        max_samples: int | None = None,
    ):
        self.pairs: list[dict] = []
        with open(pairs_path, encoding="utf-8") as f:
            for line in f:
                self.pairs.append(json.loads(line))
                if max_samples and len(self.pairs) >= max_samples:
                    break
        if not self.pairs:
            raise ValueError(f"图文对文件为空: {pairs_path}")

        self.image_root = resolve_image_root(image_root, self.pairs[0]["image"])
        self.image_preprocess = image_preprocess
        self.text_tokenizer = text_tokenizer
        self.pad_id = text_tokenizer.pad_token_id or 0

        # 类别 = 文本模板（同一病害同一作物共用一句描述）
        self.label2id: dict[str, int] = {}
        for p in self.pairs:
            self.label2id.setdefault(p["text"], len(self.label2id))

        missing = sum(0 if (self.image_root / p["image"]).exists() else 1 for p in self.pairs)
        if missing:
            ratio = missing / len(self.pairs)
            msg = f"图像缺失 {missing}/{len(self.pairs)} ({ratio:.1%})，根目录={self.image_root}"
            if ratio > 0.05:
                raise FileNotFoundError(msg + "；请检查 --image-root 是否指向 data/raw")
            print(f"[warn] {msg}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        from PIL import Image

        p = self.pairs[idx]
        img_path = self.image_root / p["image"]
        try:
            img = Image.open(img_path).convert("RGB")
            img.load()
        except Exception:
            img = Image.new("RGB", (224, 224), (0, 0, 0))

        pixel_values = self.image_preprocess(img)
        if hasattr(pixel_values, "pixel_values"):
            pixel_values = pixel_values["pixel_values"][0]
        elif isinstance(pixel_values, (list, tuple)):
            pixel_values = pixel_values[0]

        enc = self.text_tokenizer(
            p.get("text", ""), truncation=True, max_length=77, return_tensors=None
        )
        return {
            "pixel_values": pixel_values,
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "label_id": self.label2id[p["text"]],
            "pad_id": self.pad_id,
        }


def _collate_pairs(batch: list[dict]) -> dict:
    """统一 pad 文本序列，堆叠图像张量。"""
    pad_id = batch[0]["pad_id"]
    max_len = max(len(b["input_ids"]) for b in batch)

    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        input_ids[i, :n] = torch.tensor(b["input_ids"], dtype=torch.long)
        attention_mask[i, :n] = torch.tensor(b["attention_mask"], dtype=torch.long)

    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "label_ids": torch.tensor([b["label_id"] for b in batch], dtype=torch.long),
    }


# ──────────────────────────────────────────────
# 配置
# ──────────────────────────────────────────────


@dataclass
class ClipAlignConfig:
    """CLIP 对齐超参数。"""

    clip_model: str = "openai/clip-vit-base-patch32"
    image_root: Path = Path("data/raw")
    pairs_path: Path = Path("data/processed/plant_village/clip_pairs.jsonl")
    batch_size: int = 64
    learning_rate: float = 1.0e-3
    epochs: int = 3
    max_samples: int | None = None
    temperature_init: float = 0.07
    weight_decay: float = 0.01
    freeze_backbone: bool = True
    output_dir: Path = Path("checkpoints/stage1")
    log_interval: int = 20
    save_strategy: str = "epoch"
    num_workers: int = 0
    eval_samples: int = 1000  # 训练后用多少张图做图文检索评估


# ──────────────────────────────────────────────
# 模型
# ──────────────────────────────────────────────


class ClipAlignModel(nn.Module):
    """冻结 CLIP 双塔，训练图像/文本投影头 + 可学习温度。"""

    def __init__(self, clip_model: nn.Module, dim: int, config: ClipAlignConfig):
        super().__init__()
        self.clip_model = clip_model
        self.dim = dim

        if config.freeze_backbone:
            for p in self.clip_model.parameters():
                p.requires_grad_(False)
            self.clip_model.eval()

        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / config.temperature_init)))

        self.image_proj = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.text_proj = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim))

    @property
    def _device(self):
        return next(self.image_proj.parameters()).device

    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            pooled = self.clip_model.vision_model(pixel_values=pixel_values).pooler_output
            feats = self.clip_model.visual_projection(pooled)
        return F.normalize(self.image_proj(feats.float()), dim=-1)

    def encode_texts(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            pooled = self.clip_model.text_model(
                input_ids=input_ids, attention_mask=attention_mask
            ).pooler_output
            feats = self.clip_model.text_projection(pooled)
        return F.normalize(self.text_proj(feats.float()), dim=-1)

    def forward(
        self, pixel_values: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        img = self.encode_images(pixel_values)
        txt = self.encode_texts(input_ids, attention_mask)
        scale = self.logit_scale.exp().clamp(max=50.0)
        logits = (img @ txt.T) * scale
        return {"logits": logits, "img_features": img, "txt_features": txt}


# ──────────────────────────────────────────────
# 损失与指标
# ──────────────────────────────────────────────


def multi_positive_infonce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """对称 InfoNCE，同一 label 的样本互为正样本。"""
    mask = labels[:, None].eq(labels[None, :]).float()

    log_prob = F.log_softmax(logits.float(), dim=-1)
    loss_i2t = -(log_prob * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

    log_prob_t = F.log_softmax(logits.t().float(), dim=-1)
    loss_t2i = -(log_prob_t * mask.t()).sum(dim=1) / mask.t().sum(dim=1).clamp(min=1)

    return (loss_i2t.mean() + loss_t2i.mean()) / 2.0


def batch_class_acc(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """批内图文匹配命中率：预测文本所属类别是否与图像类别一致。"""
    with torch.no_grad():
        pred = logits.argmax(dim=1)
        return labels[pred].eq(labels).float().mean().item()


# ──────────────────────────────────────────────
# 训练
# ──────────────────────────────────────────────


def train_clip_alignment(config: ClipAlignConfig):
    """执行 CLIP 对比对齐训练，返回最终 checkpoint 路径。"""
    import os

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

    from src.utils.logging import get_logger

    logger = get_logger("stage1.clip_align")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"加载 CLIP 双塔: {config.clip_model} (device={device})")
    image_processor = CLIPImageProcessor.from_pretrained(config.clip_model)
    tokenizer = CLIPTokenizer.from_pretrained(config.clip_model)
    clip_full = CLIPModel.from_pretrained(config.clip_model, torch_dtype=torch.bfloat16).to(device)
    clip_full.eval()
    dim = clip_full.config.projection_dim
    logger.info(f"投影维度 dim={dim}")

    dataset = ImageTextPairDataset(
        config.pairs_path,
        config.image_root,
        image_processor.preprocess,
        tokenizer,
        config.max_samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=config.num_workers,
        pin_memory=(device == "cuda"),
        collate_fn=_collate_pairs,
    )
    logger.info(
        f"数据集: {len(dataset)} 样本 / {len(dataset.label2id)} 类, "
        f"{len(loader)} 批/epoch, 图像根目录={dataset.image_root}"
    )

    align_model = ClipAlignModel(clip_full, dim, config).to(device)
    align_model.image_proj.train()
    align_model.text_proj.train()

    trainable = [p for p in align_model.parameters() if p.requires_grad]
    logger.info(f"可训练参数: {sum(p.numel() for p in trainable) / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(
        trainable, lr=config.learning_rate, weight_decay=config.weight_decay
    )

    logger.info(
        f"开始 CLIP 对齐: {config.epochs} epochs, bs={config.batch_size}, "
        f"总批数={len(loader) * config.epochs}"
    )

    step = 0
    for epoch in range(config.epochs):
        align_model.eval()  # 冻结双塔保持 eval
        align_model.image_proj.train()
        align_model.text_proj.train()

        total_loss, total_acc, n_batches = 0.0, 0.0, 0
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device, dtype=torch.bfloat16)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            label_ids = batch["label_ids"].to(device)

            out = align_model(pixel_values, input_ids, attention_mask)
            loss = multi_positive_infonce(out["logits"], label_ids)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_acc += batch_class_acc(out["logits"], label_ids)
            n_batches += 1
            step += 1

            if step % config.log_interval == 0:
                logger.info(
                    f"epoch {epoch + 1} step {step} loss={loss.item():.4f} "
                    f"acc={batch_class_acc(out['logits'], label_ids):.3f} "
                    f"scale={align_model.logit_scale.exp().item():.2f}"
                )

        logger.info(
            f"epoch {epoch + 1} 平均 loss={total_loss / n_batches:.4f}, "
            f"平均 acc={total_acc / n_batches:.3f}"
        )

        if config.save_strategy == "epoch":
            _save_checkpoint(align_model, config, dim, dataset.label2id, epoch + 1, logger)

    final = _save_checkpoint(align_model, config, dim, dataset.label2id, None, logger)

    acc = evaluate_retrieval(align_model, dataset, device, config, logger)
    logger.info(f"训练后图文检索 Top-1 准确率: {acc:.3f}")
    logger.info(f"CLIP 对齐完成 → {final}")
    return final


def _save_checkpoint(align_model, config, dim, label2id, epoch, logger) -> Path:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    name = f"clip_align_epoch_{epoch}.pt" if epoch else "clip_align_final.pt"
    path = config.output_dir / name
    payload = {
        "image_proj": align_model.image_proj.state_dict(),
        "text_proj": align_model.text_proj.state_dict(),
        "logit_scale": align_model.logit_scale.detach().cpu(),
        "dim": dim,
        "clip_model": config.clip_model,
        "label2id": label2id,
    }
    if epoch is None:
        payload["final"] = True
    torch.save(payload, path)
    logger.info(f"已保存 → {path}")
    return path


@torch.no_grad()
def evaluate_retrieval(align_model, dataset, device, config, logger, n_samples: int | None = None) -> float:
    """用全部类别文本做文本库，在若干图像上算图文检索 Top-1 准确率。"""
    n = min(n_samples or config.eval_samples, len(dataset))
    if n <= 0:
        return 0.0

    texts = list(dataset.label2id.keys())
    tv = dataset.text_tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
    text_emb = align_model.encode_texts(tv["input_ids"].to(device), tv["attention_mask"].to(device))

    indices = torch.linspace(0, len(dataset) - 1, steps=n).long().tolist()
    subset = torch.utils.data.Subset(dataset, indices)
    loader = DataLoader(
        subset, batch_size=config.batch_size, shuffle=False,
        num_workers=config.num_workers, collate_fn=_collate_pairs,
    )

    correct, total = 0, 0
    for batch in loader:
        pixel_values = batch["pixel_values"].to(device, dtype=torch.bfloat16)
        label_ids = batch["label_ids"].to(device)
        img_emb = align_model.encode_images(pixel_values)
        pred = (img_emb @ text_emb.T).argmax(dim=1)
        correct += label_ids.eq(pred).sum().item()
        total += label_ids.numel()

    return correct / max(total, 1)
