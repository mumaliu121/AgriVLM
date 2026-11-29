"""数据采集与下载 — 对接公开农业数据集和内部数据源

支持的数据源：
- PlantVillage（病害图像分类）
- PlantDoc（田间图像）
- 农技标准 / 手册 PDF
- 农药标签数据库
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger("data.collect")


class DataCollector:
    """统一数据采集入口。"""

    def __init__(self, data_root: Path = Path("data/raw")):
        self.data_root = data_root
        (data_root / "images").mkdir(parents=True, exist_ok=True)
        (data_root / "text").mkdir(parents=True, exist_ok=True)
        (data_root / "image_text_pairs").mkdir(parents=True, exist_ok=True)
        (data_root / "metadata").mkdir(parents=True, exist_ok=True)

    # ── PlantVillage ──
    def download_plant_village(
        self,
        source_url: str,
        target_dir: str = "images/plant_village",
    ) -> int:
        """下载 PlantVillage 图像。

        实际下载逻辑使用 huggingface datasets 或直接爬取；
        这里只搭框架，返回下载文件数。
        """
        target = self.data_root / target_dir
        target.mkdir(parents=True, exist_ok=True)
        logger.info(f"[PlantVillage] 目标目录: {target}")
        logger.info("[PlantVillage] 请使用 huggingface_hub 或手动下载后放入上述目录")
        return 0

    # ── 农技文本 ──
    def ingest_text_documents(
        self,
        pdf_dir: str = "text/standards",
    ) -> list[dict[str, Any]]:
        """解析 PDF 农技文档，输出结构化文本记录。

        实际使用 PaddleOCR 做 OCR；这里返回骨架。
        """
        pdf_path = self.data_root / pdf_dir
        if not pdf_path.exists():
            logger.warning(f"PDF 目录不存在: {pdf_path}")
            return []

        docs = []
        for pdf_file in sorted(pdf_path.glob("*.pdf")):
            logger.info(f"解析: {pdf_file.name}")
            docs.append({
                "id": f"doc_{len(docs):05d}",
                "source": pdf_file.name,
                "type": "standard" if "standard" in pdf_dir else "manual",
                "raw_text": "",  # OCR 后填充
                "path": str(pdf_file),
            })

        # 保存元数据
        meta_path = self.data_root / "metadata" / "text_docs.json"
        meta_path.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"共 {len(docs)} 篇文档 → {meta_path}")
        return docs

    # ── 图文对 ──
    def pair_image_text(
        self,
        image_dir: str = "images/plant_village",
        text_source: str = "metadata/image_captions.json",
    ) -> list[dict[str, Any]]:
        """构建图文对（image_path, text）列表。"""
        image_path = self.data_root / image_dir
        text_meta = self.data_root / text_source

        if not text_meta.exists():
            logger.warning(f"图文对元数据不存在: {text_meta}，请先生成 caption")
            return []

        pairs = json.loads(text_meta.read_text(encoding="utf-8"))
        valid_pairs = []
        for p in pairs:
            img_file = image_path / p.get("image", "")
            if img_file.exists() and p.get("text"):
                valid_pairs.append({
                    "id": p["id"],
                    "image": str(img_file.relative_to(self.data_root)),
                    "text": p["text"],
                    "crop": p.get("crop", "unknown"),
                    "disease": p.get("disease", "unknown"),
                })

        logger.info(f"有效图文对: {len(valid_pairs)}/{len(pairs)}")
        return valid_pairs
