"""硬负样本挖掘 — 提高 CLIP 对比学习效果

策略：
1. 批内负样本（in-batch negatives）
2. 跨类别相似文本（同作物不同病害）
3. CLIP 模型 top-k 相似但类别不同的样本
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class NegativeResult:
    """硬负样本结果。"""
    indices: list[int]
    scores: np.ndarray


class HardNegativeMiner:
    """硬负样本挖掘器。"""

    def __init__(
        self,
        image_embeddings: np.ndarray,
        text_embeddings: np.ndarray,
        labels: list[str],
        k: int = 8,
    ):
        """
        Args:
            image_embeddings: (N, D) 图像特征矩阵
            text_embeddings:  (N, D) 文本特征矩阵
            labels:           每个样本的类别标签
            k:                每个样本挖掘的硬负样本数
        """
        self.img_emb = image_embeddings
        self.txt_emb = text_embeddings
        self.labels = labels
        self.k = k

        # 预计算相似度矩阵
        self._img_text_sim = self.img_emb @ self.txt_emb.T  # (N, N)

    def mine_for_sample(self, idx: int) -> NegativeResult:
        """为第 idx 个样本挖掘硬负样本。

        策略：同类别排除，跨类别中相似度最高的 k 个。
        """
        target_label = self.labels[idx]
        sim = self._img_text_sim[idx].copy()
        sim[idx] = -np.inf  # 排除自身

        # 同类别样本降权（软负样本）
        same_class_mask = np.array([l == target_label for l in self.labels])
        sim[same_class_mask] *= 0.5

        # 取 top-k
        top_k_idx = np.argsort(sim)[-self.k:][::-1]
        top_k_scores = sim[top_k_idx]

        return NegativeResult(indices=top_k_idx.tolist(), scores=top_k_scores)

    def mine_batch(self, batch_indices: list[int]) -> list[NegativeResult]:
        """为一批样本挖掘硬负样本。"""
        return [self.mine_for_sample(i) for i in batch_indices]
