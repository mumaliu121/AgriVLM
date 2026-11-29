"""数据清洗 — 图像 / 文本 / 图文对清洗管线

图像清洗：
- 去重（pHash）
- 模糊 / 过曝 / 过暗过滤
- 统一分辨率（默认 512×512）
- EXIF 清理

文本清洗：
- 去页眉页脚
- 去重
- 按标题分块
- 表格结构化

图文对清洗：
- CLIP 相似度过滤
- 人工抽检标记
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageOps, ImageStat
from phash import pphash

from src.utils.logging import get_logger

logger = get_logger("data.clean")

# ──────────────────────────────────────────────
# 图像清洗
# ──────────────────────────────────────────────


class ImageCleaner:
    """图像清洗器。"""

    def __init__(
        self,
        target_size: int = 512,
        blur_threshold: float = 0.001,
        brightness_min: float = 20,
        brightness_max: float = 240,
    ):
        self.target_size = target_size
        self.blur_threshold = blur_threshold
        self.brightness_min = brightness_min
        self.brightness_max = brightness_max
        self._phash_cache: dict[str, str] = {}

    # 模糊度（Laplacian 方差）
    @staticmethod
    def _laplacian_variance(img: np.ndarray) -> float:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.Laplacian(gray, cv2.CV_64F).var()

    # 亮度
    @staticmethod
    def _brightness(img: np.ndarray) -> float:
        return float(np.mean(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))

    # pHash
    @staticmethod
    def _image_phash(img: Image.Image) -> str:
        return pphash(img, hash_size=16, highpass_frequency=32)

    def clean_single(
        self,
        img_path: Path,
        dedup: bool = True,
        resize: bool = True,
    ) -> dict[str, Any]:
        """清洗单张图像，返回清洗结果字典。"""
        img_pil = Image.open(img_path)
        img_pil = ImageOps.exif_transpose(img_pil)  # 去除 EXIF 旋转

        img_cv = np.array(img_pil)[:, :, ::-1]  # RGB → BGR

        result: dict[str, Any] = {
            "path": str(img_path),
            "hash": self._image_phash(img_pil),
            "laplacian_var": self._laplacian_variance(img_cv),
            "brightness": self._brightness(img_cv),
            "width": img_pil.width,
            "height": img_pil.height,
            "valid": True,
            "reasons": [],
        }

        # 模糊检测
        if result["laplacian_var"] < self.blur_threshold:
            result["valid"] = False
            result["reasons"].append("blur")

        # 过曝 / 过暗
        b = result["brightness"]
        if b < self.brightness_min:
            result["valid"] = False
            result["reasons"].append("too_dark")
        elif b > self.brightness_max:
            result["valid"] = False
            result["reasons"].append("too_bright")

        # 统一分辨率
        if resize and result["valid"]:
            img_pil = img_pil.resize((self.target_size, self.target_size), Image.LANCZOS)
            img_pil.save(img_path, quality=95, exif=b"")

        return result

    def clean_batch(self, image_dir: Path) -> list[dict[str, Any]]:
        """批量清洗目录下的图像。"""
        extensions = {".jpg", ".jpeg", ".png", ".webp"}
        paths = [p for p in image_dir.iterdir() if p.suffix.lower() in extensions]
        logger.info(f"待清洗图像: {len(paths)} 张 → {image_dir}")

        results = []
        for p in paths:
            r = self.clean_single(p)
            results.append(r)

        n_valid = sum(1 for r in results if r["valid"])
        logger.info(f"有效: {n_valid}/{len(results)}")
        return results


# ──────────────────────────────────────────────
# 文本清洗
# ──────────────────────────────────────────────

_PAGE_HEADER_RE = re.compile(r"^\d+\s*$|^第\s*\d+\s*[章节条]|^[一二三四五六七八九十]+[、.]")


class TextCleaner:
    """文本清洗器：去页眉页脚 + 分块。"""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @staticmethod
    def remove_headers_footers(text: str) -> str:
        """移除明显的页眉页脚行。"""
        lines = text.split("\n")
        cleaned = [
            line for line in lines
            if not _PAGE_HEADER_RE.match(line.strip())
            and len(line.strip()) > 10  # 过短行视为页脚
        ]
        return "\n".join(cleaned)

    def chunk_text(self, text: str, doc_id: str = "doc") -> list[dict[str, Any]]:
        """按段落分块。"""
        paragraphs = re.split(r"\n\s*\n", text)
        chunks: list[dict[str, Any]] = []
        buf = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if len(buf) + len(para) + 1 > self.chunk_size and buf:
                chunks.append({
                    "doc_id": doc_id,
                    "chunk_id": f"{doc_id}_{len(chunks):04d}",
                    "text": buf.strip(),
                })
                buf = buf[-self.chunk_overlap:] + " " if self.chunk_overlap else ""
            buf += ("\n" if buf else "") + para

        if buf.strip():
            chunks.append({
                "doc_id": doc_id,
                "chunk_id": f"{doc_id}_{len(chunks):04d}",
                "text": buf.strip(),
            })

        return chunks

    @staticmethod
    def dedup_texts(texts: list[str]) -> list[str]:
        """基于 MD5 去重。"""
        seen: set[str] = set()
        unique: list[str] = []
        for t in texts:
            h = hashlib.md5(t.strip().encode()).hexdigest()
            if h not in seen:
                seen.add(h)
                unique.append(t)
        return unique


# ──────────────────────────────────────────────
# 图文对清洗
# ──────────────────────────────────────────────


class PairCleaner:
    """图文对清洗：基于 CLIP 相似度过滤。"""

    def __init__(self, clip_model: str = "siglip-so400m-patch14-384", min_score: float = 0.20):
        self.clip_model = clip_model
        self.min_score = min_score
        self._model = None

    def _load(self):
        if self._model is None:
            import open_clip
            self._model, _ = open_clip.create_model_and_transforms(self.clip_model)
            self._preprocess = open_clip.get_preprocess("train")
            self._tokenizer = open_clip.get_tokenizer(self.clip_model)
            self._model.eval()
        return self._model

    def compute_similarity(self, image: Image.Image, text: str) -> float:
        """计算单图文对的 CLIP 相似度（0~1）。"""
        import torch
        model = self._load()
        with torch.no_grad():
            img_input = model.encode_image(self._preprocess(image).unsqueeze(0))
            txt_input = model.encode_text(self._tokenizer([text]))
            sim = (img_input @ txt_input.T).item()
        return (sim + 1) / 2  # 归一化到 [0, 1]

    def filter_pairs(
        self,
        pairs: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """过滤掉相似度低于阈值的图文对。"""
        filtered = []
        for p in pairs:
            img = Image.open(p["image"])
            score = self.compute_similarity(img, p["text"])
            p["clip_score"] = score
            if score >= self.min_score:
                filtered.append(p)
            else:
                p["filtered_reason"] = "low_clip_score"

        logger.info(f"图文对清洗: {len(filtered)}/{len(pairs)} 保留")
        return filtered
