"""Stage 1 对齐后的图文编码器（供 RAG / 评估复用）

读取 ``clip_align_final.pt``（image_proj / text_proj / logit_scale），
把 CLIP ViT-B/32 特征映射到农业图文共享空间，输出 L2 归一化向量。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.stage1.clip_align import ClipAlignConfig, ClipAlignModel


class Stage1Embedder:
    """Stage 1 投影编码器。"""

    def __init__(self, ckpt_path: Path | str, device: str | None = None):
        from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

        self.ckpt_path = Path(ckpt_path)
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"Stage 1 checkpoint 不存在: {self.ckpt_path}")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(self.ckpt_path, map_location="cpu")
        self.clip_name: str = ckpt["clip_model"]
        self.dim: int = ckpt["dim"]
        self.label2id: dict[str, int] = ckpt.get("label2id", {})

        self.image_processor = CLIPImageProcessor.from_pretrained(self.clip_name)
        self.tokenizer = CLIPTokenizer.from_pretrained(self.clip_name)
        clip = CLIPModel.from_pretrained(self.clip_name, torch_dtype=torch.bfloat16).to(self.device)
        clip.eval()

        config = ClipAlignConfig(clip_model=self.clip_name)
        self.model = ClipAlignModel(clip, self.dim, config).to(self.device)
        self.model.image_proj.load_state_dict(ckpt["image_proj"])
        self.model.text_proj.load_state_dict(ckpt["text_proj"])
        self.model.logit_scale.data = ckpt["logit_scale"].to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode_images(self, images: list) -> np.ndarray:
        """PIL 图像列表 → [N, dim] 归一化向量。"""
        batch = self.image_processor(images, return_tensors="pt")
        pixel_values = batch["pixel_values"].to(self.device, dtype=torch.bfloat16)
        emb = self.model.encode_images(pixel_values)
        return emb.float().cpu().numpy().astype("float32")

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """文本列表 → [N, dim] 归一化向量。"""
        enc = self.tokenizer(
            texts, padding=True, truncation=True, max_length=77, return_tensors="pt"
        )
        emb = self.model.encode_texts(
            enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
        )
        return emb.float().cpu().numpy().astype("float32")
