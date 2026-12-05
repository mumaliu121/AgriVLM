"""Stage 4: 多模态 RAG 管线

检索路径：
1. 图像 embedding → 检索相似病例
2. 文本 query → BGE-M3 embedding → 知识库检索
3. 知识图谱 → 补充"病害-农药-安全间隔期"关系
4. Reranker 重排

轻量实现：使用 sentence-transformers (all-MiniLM-L6-v2, 22M 参数) 构建 FAISS 索引，
在 6GB 显存机器上可跑通。如需更高质量可换 BGE-M3 + FlagEmbedding。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from src.utils.logging import get_logger

logger = get_logger("stage4.rag")


class AgriRAG:
    """农业知识库 RAG 检索器。"""

    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        reranker_model: str | None = None,
        index_path: Path | None = None,
        top_k_retrieve: int = 10,
        top_k_rerank: int = 5,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ):
        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
        self.index_path = index_path or Path("checkpoints/stage4/knowledge_index")
        self.top_k_retrieve = top_k_retrieve
        self.top_k_rerank = top_k_rerank
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self._encoder = None
        self._reranker = None
        self._index = None

    # ── 延迟加载模型 ──
    def _load_embedding(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self.embedding_model)
            logger.info(f"加载 embedding 模型: {self.embedding_model}")
        return self._encoder

    def _load_reranker(self):
        if self._reranker is None:
            if self.reranker_model is None:
                return None
            from FlagEmbedding import FlagReranker
            self._reranker = FlagReranker(self.reranker_model)
            logger.info(f"加载 reranker: {self.reranker_model}")
        return self._reranker

    # ── 索引构建 ──
    def build_index(
        self,
        knowledge_docs: list[dict[str, Any]],
        image_dir: Path | None = None,
    ) -> None:
        """从知识库文档构建向量索引。

        支持三种来源：
        - 农药标签（结构化的 JSON）
        - 栽培手册（PDF 分块）
        - 病害指南（图文对）
        """
        import faiss

        encoder = self._load_embedding()

        # 分块
        all_chunks: list[dict[str, Any]] = []
        for doc in knowledge_docs:
            text = doc.get("text", "")
            chunks = self._chunk_text(text, doc.get("id", "doc"))
            all_chunks.extend(chunks)

        # 去重（同一文本可能来自多个 doc）
        seen_texts: set[str] = set()
        dedup_chunks = []
        for c in all_chunks:
            key = c["text"][:200]
            if key in seen_texts:
                continue
            seen_texts.add(key)
            dedup_chunks.append(c)
        all_chunks = dedup_chunks

        # 向量化
        logger.info(f"向量化 {len(all_chunks)} 个 chunk...")
        embeddings = encoder.encode([c["text"] for c in all_chunks], show_progress_bar=False)
        embeddings = np.array(embeddings, dtype="float32")
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

        # 建索引
        dim = embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(embeddings)

        # 保存
        self.index_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self.index_path / "index.faiss"))
        with open(self.index_path / "chunks.json", "w", encoding="utf-8") as f:
            json.dump(all_chunks, f, ensure_ascii=False, indent=2)

        logger.info(f"索引构建完成: {len(all_chunks)} chunks, dim={dim}")

    def _chunk_text(self, text: str, doc_id: str) -> list[dict[str, Any]]:
        """简单文本分块。"""
        chunks = []
        if not text.strip():
            return chunks
        step = max(1, self.chunk_size - self.chunk_overlap)
        for i in range(0, len(text), step):
            chunk = text[i : i + self.chunk_size]
            if not chunk.strip():
                continue
            chunks.append({
                "doc_id": doc_id,
                "chunk_id": f"{doc_id}_{i//self.chunk_size:04d}",
                "text": chunk,
            })
        return chunks

    # ── 加载 ──
    def load(self) -> None:
        """从磁盘加载已建索引。"""
        import faiss
        idx_path = self.index_path / "index.faiss"
        if not idx_path.exists():
            logger.warning(f"索引文件不存在: {idx_path}")
            return
        self._index = faiss.read_index(str(idx_path))
        chunks = self._load_chunks()
        logger.info(f"索引已加载: {chunks} chunks, dim={self._index.d}")

    # ── 检索 ──
    def retrieve_text(
        self,
        query: str,
        crop: str = "",
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """文本检索：query → top-k 相关 chunk。"""
        if self._index is None:
            logger.warning("索引未加载，请先调用 build_index() 或 load()")
            return []

        encoder = self._load_embedding()
        q = f"{crop} {query}".strip() if crop else query
        query_vec = encoder.encode([q], show_progress_bar=False).astype("float32")
        query_vec = query_vec / np.linalg.norm(query_vec, axis=1, keepdims=True)

        k = top_k or self.top_k_retrieve
        scores, indices = self._index.search(query_vec, min(k, self._index.ntotal))
        chunks = self._load_chunks()

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(chunks):
                continue
            c = chunks[idx]
            results.append({
                "chunk_id": int(idx),
                "doc_id": c.get("doc_id", ""),
                "score": float(score),
                "text": c.get("text", ""),
            })

        return results[: (top_k or self.top_k_rerank)]

    def retrieve(
        self,
        image_bytes: bytes,
        description: str,
        crop: str = "",
    ) -> list[dict[str, Any]]:
        """多模态检索：图像 + 描述 → top-k 相关 chunk。"""
        # 1. 文本检索（描述 + 作物名）
        text_results = self.retrieve_text(description, crop)

        # 2. 图像 embedding 检索（需要图像索引）
        img_results = []
        try:
            img_results = self._retrieve_by_image(image_bytes)
        except Exception as e:
            logger.warning(f"图像检索跳过: {e}")

        # 合并 + 去重
        merged = self._merge_results(text_results, img_results)
        return merged[:self.top_k_rerank]

    def _retrieve_by_image(self, image_bytes: bytes) -> list[dict[str, Any]]:
        """图像向量检索（如果已建图像索引）。"""
        import io
        from PIL import Image
        import faiss

        img_index_path = self.index_path / "image_index.faiss"
        if not img_index_path.exists():
            return []

        img_index = faiss.read_index(str(img_index_path))
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # 用 CLIP 编码图像
        import open_clip
        encoder = open_clip.create_model(self.embedding_model)
        preprocess = open_clip.get_preprocess("train")

        import torch
        with torch.no_grad():
            img_vec = encoder.encode_image(preprocess(img).unsqueeze(0))
            img_vec = (img_vec / img_vec.norm()).numpy().astype("float32")

        scores, indices = img_index.search(img_vec, self.top_k_retrieve)
        return [{"chunk_id": int(i), "score": float(s), "source": "image"}
                for s, i in zip(scores[0], indices[0]) if i >= 0]

    def _merge_results(
        self,
        text_results: list[dict[str, Any]],
        img_results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """合并文本和图像检索结果（去重 + 加权）。"""
        seen: set[int] = set()
        merged = []
        for r in img_results:
            cid = r.get("chunk_id")
            if cid not in seen:
                r["weight"] = 0.6
                merged.append(r)
                seen.add(cid)
        for r in text_results:
            cid = r.get("chunk_id")
            if cid not in seen:
                r["weight"] = 1.0
                merged.append(r)
                seen.add(cid)
            else:
                for m in merged:
                    if m.get("chunk_id") == cid:
                        m["weight"] = max(m.get("weight", 0), 1.0)

        merged.sort(key=lambda x: x.get("weight", 0) * x.get("score", 0), reverse=True)
        return merged

    def _load_chunks(self) -> list[dict[str, Any]]:
        """加载已保存的 chunk 列表。"""
        chunk_file = self.index_path / "chunks.json"
        if not chunk_file.exists():
            return []
        return json.loads(chunk_file.read_text(encoding="utf-8"))

    def _rerank(
        self,
        query: str,
        results: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Reranker 重排。"""
        if not results:
            return []

        docs = [chunks[r["chunk_id"]]["text"] for r in results if r["chunk_id"] < len(chunks)]
        if not docs:
            return []

        reranker = self._load_reranker()
        if reranker is None:
            return results

        pairs = [[query, d] for d in docs]
        scores = reranker.compute_score(pairs)

        for r, s in zip(results, scores):
            r["rerank_score"] = float(s)

        results.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        return results
