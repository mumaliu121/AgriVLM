"""数据配比与打包 — Stage 0 预训练数据混合器

按照 config.yaml 中 stage0.data_config.ratios 配置，
将标准 / 手册 / 论文 / 问答 / 通用文本按比例混合打包。
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger("stage0.data_mixer")


class DataMixer:
    """农业领域文本数据混合器。"""

    def __init__(
        self,
        text_dir: Path,
        ratios: dict[str, float],
        total_tokens: int = 300_000_000,
        seed: int = 42,
    ):
        self.text_dir = text_dir
        self.ratios = ratios
        self.total_tokens = total_tokens
        self.rng = random.Random(seed)

        # 各类别对应的子目录
        self.source_map = {
            "standards": "standards",
            "manuals": "manuals",
            "papers": "papers",
            "qa_pairs": "qa_pairs",
            "general": "general",
        }

    def _load_category(self, category: str) -> list[str]:
        """加载指定类别的文本样本。"""
        sub_dir = self.text_dir / self.source_map.get(category, category)
        if not sub_dir.exists():
            logger.warning(f"类别目录不存在: {sub_dir}")
            return []

        texts = []
        for f in sorted(sub_dir.glob("*.jsonl")):
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    record = json.loads(line)
                    texts.append(record.get("text", ""))

        return [t for t in texts if t.strip()]

    def sample(self) -> list[str]:
        """按配比采样文本样本。"""
        samples: list[str] = []
        for category, ratio in self.ratios.items():
            target = int(self.total_tokens * ratio / 1024)  # 粗略按 1024 token/样本
            pool = self._load_category(category)
            if not pool:
                logger.warning(f"类别 '{category}' 无数据，跳过")
                continue
            chosen = self.rng.sample(pool, k=min(len(pool), target))
            samples.extend(chosen)
            logger.info(f"类别 '{category}': 采样 {len(chosen)}/{len(pool)}")

        self.rng.shuffle(samples)
        logger.info(f"总采样: {len(samples)} 条")
        return samples

    def save(self, output_path: Path) -> None:
        """保存采样结果。"""
        samples = self.sample()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps({"text": s}, ensure_ascii=False) + "\n")
        logger.info(f"预训练数据混合完成 → {output_path} ({len(samples)} 条)")
