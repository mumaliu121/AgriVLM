"""Stage 1 评估：图文检索指标"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.utils.metrics import recall_at_k, mrr
from src.utils.logging import get_logger

logger = get_logger("stage1.eval_retrieval")


class RetrievalEvaluator:
    """图文检索评估器。

    支持双向检索：
    - image → text（图搜文）
    - text → image（文搜图）
    """

    def __init__(
        self,
        image_embeddings: np.ndarray,
        text_embeddings: np.ndarray,
        labels: list[str],
        test_pairs: list[dict[str, Any]],
        recall_ks: list[int] = [1, 5, 10],
    ):
        self.img_emb = image_embeddings
        self.txt_emb = text_embeddings
        self.labels = labels
        self.test_pairs = test_pairs
        self.recall_ks = recall_ks

        # 归一化
        self.img_emb = self._normalize(self.img_emb)
        self.txt_emb = self._normalize(self.txt_emb)

    @staticmethod
    def _normalize(x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return x / norms

    # ── 图搜文 ──
    def image_to_text(self) -> dict[str, float]:
        """图像检索文本。"""
        retrieved = []
        relevant = []
        for pair in self.test_pairs:
            img_vec = self._normalize(pair["image_emb"].reshape(1, -1))[0]
            sims = self.txt_emb @ img_vec
            top_k = np.argsort(sims)[::-1][:10]
            retrieved.append([self.labels[i] for i in top_k])
            relevant.append({self.labels[pair["text_idx"]]})

        results = {}
        for k in self.recall_ks:
            results[f"img2txt_recall@{k}"] = recall_at_k(retrieved, relevant, k)
        results["img2txt_mrr"] = mrr(retrieved, relevant)

        logger.info(f"图搜文: {results}")
        return results

    # ── 文搜图 ──
    def text_to_image(self) -> dict[str, float]:
        """文本检索图像。"""
        retrieved = []
        relevant = []
        for pair in self.test_pairs:
            txt_vec = self._normalize(pair["text_emb"].reshape(1, -1))[0]
            sims = self.img_emb @ txt_vec
            top_k = np.argsort(sims)[::-1][:10]
            retrieved.append([self.labels[i] for i in top_k])
            relevant.append({self.labels[pair["img_idx"]]})

        results = {}
        for k in self.recall_ks:
            results[f"txt2img_recall@{k}"] = recall_at_k(retrieved, relevant, k)
        results["txt2img_mrr"] = mrr(retrieved, relevant)

        logger.info(f"文搜图: {results}")
        return results

    # ── 全量评估 ──
    def evaluate(self) -> dict[str, float]:
        results = {
            **self.image_to_text(),
            **self.text_to_image(),
        }
        logger.info(f"检索评估汇总: {results}")
        return results
