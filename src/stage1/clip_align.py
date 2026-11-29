"""Stage 1: CLIP 式图文对比对齐

目标：让农业图像和农业文本共享语义空间
模型：SigLIP / Chinese-CLIP
损失：InfoNCE + 硬负样本
数据：5-10 万图文对
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.utils.logging import get_logger

logger = get_logger("stage1.clip_align")


# ──────────────────────────────────────────────
# 数据集
# ──────────────────────────────────────────────


class ImageTextPairDataset(Dataset):
    """加载图文对数据。"""

    def __init__(
        self,
        pairs_path: Path,
        image_root: Path,
        image_preprocess,
        tokenizer,
    ):
        self.pairs = []
        with open(pairs_path, encoding="utf-8") as f:
            for line in f:
                self.pairs.append(json.loads(line))

        self.image_root = image_root
        self.image_preprocess = image_preprocess
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx):
        p = self.pairs[idx]
        from PIL import Image
        img = Image.open(self.image_root / p["image"]).convert("RGB")
        img = self.image_preprocess(img)
        text = self.tokenizer(
            p["text"],
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        return {
            "image": img,
            "text_input": text["input_ids"].squeeze(0),
            "label": p.get("disease", ""),
        }


# ──────────────────────────────────────────────
# 对齐模型
# ──────────────────────────────────────────────


@dataclass
class ClipAlignConfig:
    """CLIP 对齐超参数。"""
    image_model: str = "siglip-so400m-patch14-384"
    text_model: str = "shibing6241212/chara_clip_vit_large"
    batch_size: int = 256
    learning_rate: float = 1.0e-5
    epochs: int = 20
    temperature_init: float = 0.07
    temperature_learnable: bool = True
    weight_decay: float = 0.01
    output_dir: Path = Path("checkpoints/stage1")
    log_interval: int = 50


class ClipAlignModel(nn.Module):
    """可学习的温度参数 + InfoNCE 损失。

    在实际训练中，冻结 CLIP 的图像/文本编码器，
    只训练温度参数（和可选的投影层）。
    """

    def __init__(self, image_encoder, text_encoder, config: ClipAlignConfig):
        super().__init__()
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder

        # 可学习温度
        if config.temperature_learnable:
            self.logit_scale = nn.Parameter(
                torch.tensor(math.log(1.0 / config.temperature_init))
            )
        else:
            self.logit_scale = nn.Parameter(
                torch.tensor(1.0 / config.temperature_init), requires_grad=False
            )

        # 可选投影层
        self.image_proj = nn.Identity()
        self.text_proj = nn.Identity()

    def forward(
        self,
        images: torch.Tensor,
        text_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        img_features = self.image_encoder(images)
        txt_features = self.text_encoder(text_ids)

        img_features = self.image_proj(img_features)
        txt_features = self.text_proj(txt_features)

        img_features = nn.functional.normalize(img_features, dim=-1)
        txt_features = nn.functional.normalize(txt_features, dim=-1)

        logits = (img_features @ txt_features.T) * self.logit_scale.exp()
        return {"logits": logits, "img_features": img_features, "txt_features": txt_features}


def infonce_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """对称 InfoNCE 损失（image→text + text→image）。"""
    loss_i2t = nn.functional.cross_entropy(logits, labels)
    loss_t2i = nn.functional.cross_entropy(logits.T, labels)
    return (loss_i2t + loss_t2i) / 2.0


# ──────────────────────────────────────────────
# 训练入口
# ──────────────────────────────────────────────


def train_clip_alignment(
    config: ClipAlignConfig,
    pairs_path: Path,
    image_root: Path,
):
    """执行 CLIP 对齐训练。

    实际使用 open_clip 框架；这里是核心逻辑骨架。
    """
    import open_clip

    # 加载模型
    model, _, preprocess = open_clip.create_model_and_transforms(config.image_model)
    tokenizer = open_clip.get_tokenizer(config.image_model)

    # 提取编码器
    image_encoder = model.image_encoder
    text_encoder = model.tokenizer if hasattr(model, "tokenizer") else model

    align_model = ClipAlignModel(image_encoder, text_encoder, config)
    align_model.cuda()

    # 数据
    dataset = ImageTextPairDataset(pairs_path, image_root, preprocess, tokenizer)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )

    # 优化器
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in align_model.parameters() if p.requires_grad],
             "lr": config.learning_rate},
        ],
        weight_decay=config.weight_decay,
    )

    logger.info(f"开始 CLIP 对齐训练: {config.epochs} epochs, bs={config.batch_size}")

    for epoch in range(config.epochs):
        align_model.train()
        total_loss = 0.0
        for step, batch in enumerate(loader):
            images = batch["image"].cuda()
            text_ids = batch["text_input"].cuda()

            output = align_model(images, text_ids)
            labels = torch.arange(len(batch))
            loss = infonce_loss(output["logits"], labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if (step + 1) % config.log_interval == 0:
                logger.info(
                    f"epoch {epoch+1} step {step+1} "
                    f"loss={loss.item():.4f} "
                    f"temp={output['logits'].mean().item():.4f}"
                )

        avg_loss = total_loss / len(loader)
        logger.info(f"epoch {epoch+1} 平均 loss: {avg_loss:.4f}")
        config.output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            align_model.state_dict(),
            config.output_dir / f"clip_align_epoch_{epoch+1}.pt",
        )

    logger.info("CLIP 对齐训练完成")
    return config.output_dir / "clip_align_final.pt"
