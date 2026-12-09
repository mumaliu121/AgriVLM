"""Stage 4: 多模态 RAG 管线

检索路径：
1. 文本 query → BGE-zh embedding → 知识库检索
2. 图像 → Stage 1 投影 → 与知识 chunk 的文本投影比对（图文共享空间检索）
3. 合并去重 + 可选 reranker 重排

说明：
- 文本索引默认 ``BAAI/bge-small-zh-v1.5``（中文），建索引与查询都做 L2 归一化，
  查询侧加 BGE 官方前缀。
- 图文索引使用 Stage 1 的 ``text_proj`` 编码知识 chunk，查询图像用 ``image_proj``，
  两者共享同一空间（checkpoints/stage1/clip_align_final.pt）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.logging import get_logger

logger = get_logger("stage4.rag")

DEFAULT_EMBEDDING = "BAAI/bge-small-zh-v1.5"
BGE_ZH_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
STAGE1_CLASS_INDEX_FILE = "stage1_classes.faiss"


class AgriRAG:
    """农业知识库 RAG 检索器。"""

    def __init__(
        self,
        embedding_model: str = DEFAULT_EMBEDDING,
        reranker_model: str | None = None,
        index_path: Path | None = None,
        stage1_ckpt: Path | None = None,
        top_k_retrieve: int = 10,
        top_k_rerank: int = 5,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ):
        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
        self.index_path = Path(index_path or "checkpoints/stage4/knowledge_index")
        self.stage1_ckpt = Path(stage1_ckpt or "checkpoints/stage1/clip_align_final.pt")
        self.top_k_retrieve = top_k_retrieve
        self.top_k_rerank = top_k_rerank
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self._encoder = None
        self._reranker = None
        self._stage1 = None
        self._index = None
        self._chunks: list[dict[str, Any]] | None = None

    # ── 延迟加载 ──
    def _load_embedding(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.embedding_model)
            logger.info(f"加载 embedding 模型: {self.embedding_model}")
        return self._encoder

    def _load_reranker(self):
        if self.reranker_model is None:
            return None
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(self.reranker_model)
            logger.info(f"加载 reranker: {self.reranker_model}")
        return self._reranker

    def _load_stage1(self):
        if self._stage1 is None:
            from src.stage1.embedder import Stage1Embedder

            self._stage1 = Stage1Embedder(self.stage1_ckpt)
            logger.info(f"加载 Stage 1 编码器: {self.stage1_ckpt}")
        return self._stage1

    def _encode_docs(self, texts: list[str]) -> np.ndarray:
        emb = self._load_embedding().encode(texts, show_progress_bar=False)
        return self._normalize(np.asarray(emb, dtype="float32"))

    def _encode_query(self, text: str) -> np.ndarray:
        if "bge" in self.embedding_model.lower():
            text = BGE_ZH_QUERY_PREFIX + text
        emb = self._load_embedding().encode([text], show_progress_bar=False)
        return self._normalize(np.asarray(emb, dtype="float32"))

    @staticmethod
    def _normalize(emb: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(emb, axis=-1, keepdims=True)
        return emb / np.clip(norm, 1e-8, None)

    # ── 索引构建 ──
    def build_index(self, knowledge_docs: list[dict[str, Any]]) -> None:
        """从知识库文档构建文本向量索引 + chunks 元数据。"""
        import faiss

        all_chunks: list[dict[str, Any]] = []
        for doc in knowledge_docs:
            all_chunks.extend(
                self._chunk_text(
                    doc.get("text", ""),
                    doc.get("id", "doc"),
                    crop=doc.get("crop", ""),
                    disease=doc.get("disease", ""),
                )
            )

        # 去重（同一句可能来自多个 doc）
        seen: set[str] = set()
        dedup: list[dict[str, Any]] = []
        for c in all_chunks:
            key = c["text"][:200]
            if key in seen:
                continue
            seen.add(key)
            dedup.append(c)
        all_chunks = dedup

        logger.info(f"向量化 {len(all_chunks)} 个 chunk (model={self.embedding_model})...")
        embeddings = self._encode_docs([c["text"] for c in all_chunks])

        self._index = faiss.IndexFlatIP(embeddings.shape[1])
        self._index.add(embeddings)

        self.index_path.mkdir(parents=True, exist_ok=True)
        self._write_faiss(self._index, self.index_path / "index.faiss")
        self._chunks = all_chunks
        self._save_chunks(all_chunks)
        logger.info(f"文本索引完成: {len(all_chunks)} chunks, dim={embeddings.shape[1]}")

    def build_stage1_index(self) -> None:
        """构建 25 类图文分类索引 + 类别元数据。

        Stage 1 的文本塔只在英文类别模板上训练过，直接编码中文知识块效果差；
        因此这里索引英文类别模板，图像检索时先分类，再按类别过滤知识块。
        """
        import faiss

        embedder = self._load_stage1()
        classes = self._load_stage1_classes()

        texts = [c["text"] for c in classes]
        embeddings = self._normalize(embedder.encode_texts(texts))

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        self._write_faiss(index, self.index_path / STAGE1_CLASS_INDEX_FILE)
        (self.index_path / "stage1_meta.json").write_text(
            json.dumps(
                {
                    "checkpoint": str(self.stage1_ckpt),
                    "n_classes": len(classes),
                    "dim": int(embeddings.shape[1]),
                    "index": STAGE1_CLASS_INDEX_FILE,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info(f"Stage 1 类别索引完成: {len(classes)} 类, dim={embeddings.shape[1]}")

    def _load_stage1_classes(self) -> list[dict[str, str]]:
        """类别文本 → 作物/病害。类别来自 Stage 1 checkpoint，映射取自图文对数据。"""
        embedder = self._load_stage1()
        text2meta: dict[str, dict[str, str]] = {}
        pairs_path = Path("data/processed/plant_village/clip_pairs.jsonl")
        if pairs_path.exists():
            with pairs_path.open(encoding="utf-8") as f:
                for line in f:
                    p = json.loads(line)
                    text2meta.setdefault(
                        p["text"], {"crop": p.get("crop", ""), "disease": p.get("disease", "")}
                    )

        # 知识库病害名与 PlantVillage 标签不完全一致（如 cercospora vs cercospora_leaf_spot_...）
        kb_diseases = {c.get("disease", "") for c in self._load_chunks()}
        kb_diseases.discard("")

        classes = []
        for text in embedder.label2id:
            meta = text2meta.get(text, {})
            disease = self._resolve_disease(meta.get("disease", ""), kb_diseases)
            classes.append({"text": text, "crop": meta.get("crop", ""), "disease": disease})
        return classes

    @staticmethod
    def _resolve_disease(disease: str, kb_diseases: set[str]) -> str:
        """把数据集病害名对齐到知识库里的写法（前缀/包含匹配）。"""
        if not disease or disease in kb_diseases:
            return disease
        for kb in kb_diseases:
            if disease.startswith(kb) or kb.startswith(disease):
                return kb
        for kb in kb_diseases:
            if kb in disease or disease in kb:
                return kb
        return disease

    def _chunk_text(self, text: str, doc_id: str, crop: str = "", disease: str = "") -> list[dict[str, Any]]:
        if not text.strip():
            return []
        step = max(1, self.chunk_size - self.chunk_overlap)
        chunks = []
        for i in range(0, len(text), step):
            chunk = text[i : i + self.chunk_size]
            if not chunk.strip():
                continue
            chunks.append({
                "doc_id": doc_id,
                "chunk_id": f"{doc_id}_{i // self.chunk_size:04d}",
                "text": chunk,
                "crop": crop,
                "disease": disease,
            })
        return chunks

    # ── 加载 ──
    def load(self) -> None:
        idx_path = self.index_path / "index.faiss"
        if not idx_path.exists():
            logger.warning(f"索引文件不存在: {idx_path}")
            return
        self._index = self._read_faiss(idx_path)
        self._chunks = self._load_chunks()
        logger.info(f"文本索引已加载: {len(self._chunks)} chunks, dim={self._index.d}")

    # ── faiss 读写（避开中文路径的窄字符 open 问题）──
    @staticmethod
    def _write_faiss(index, path: Path) -> None:
        import faiss

        Path(path).write_bytes(faiss.serialize_index(index).tobytes())

    @staticmethod
    def _read_faiss(path: Path):
        import faiss
        import numpy as np

        buf = np.frombuffer(Path(path).read_bytes(), dtype="uint8")
        return faiss.deserialize_index(buf)

    # ── 检索 ──
    def retrieve_text(
        self,
        query: str,
        crop: str = "",
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        if self._index is None:
            logger.warning("索引未加载，请先调用 build_index() 或 load()")
            return []

        q = f"{crop} {query}".strip() if crop else query
        query_vec = self._encode_query(q)

        k = min(top_k or self.top_k_retrieve, self._index.ntotal)
        scores, indices = self._index.search(query_vec, k)
        chunks = self._chunks if self._chunks is not None else self._load_chunks()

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
                "source": "text",
            })
        return results[: (top_k or self.top_k_rerank)]

    def retrieve(
        self,
        image_bytes: bytes,
        description: str,
        crop: str = "",
    ) -> list[dict[str, Any]]:
        """多模态检索：图像 + 描述 → 合并后的 top-k chunk。"""
        candidate_k = max(self.top_k_retrieve, self.top_k_rerank)
        text_results = self.retrieve_text(description, crop, top_k=candidate_k)

        img_results: list[dict[str, Any]] = []
        try:
            img_results = self._retrieve_by_image(image_bytes, top_k=candidate_k)
        except Exception as e:  # 图像索引缺失/损坏时退化为纯文本检索
            logger.warning(f"图像检索跳过: {e}")

        merged = self._merge_results(text_results, img_results, crop=crop)
        return merged[: self.top_k_rerank]

    def _retrieve_by_image(self, image_bytes: bytes, top_k: int = 10) -> list[dict[str, Any]]:
        """图像 → Stage 1 分类 → 命中类别的知识块。"""
        import io
        from collections import defaultdict

        from PIL import Image

        index_path = self.index_path / STAGE1_CLASS_INDEX_FILE
        if not index_path.exists():
            return []

        embedder = self._load_stage1()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_vec = self._normalize(embedder.encode_images([img]))  # [1, dim]

        index = self._read_faiss(index_path)
        classes = self._load_stage1_classes()
        scores, indices = index.search(img_vec, min(5, index.ntotal))

        chunks = self._chunks if self._chunks is not None else self._load_chunks()
        by_disease: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        for i, c in enumerate(chunks):
            by_disease[c.get("disease", "")].append((i, c))

        results: list[dict[str, Any]] = []
        seen: set[int] = set()
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0 or idx >= len(classes):
                continue
            cls = classes[int(idx)]
            # 按 Stage 1 排名分配证据：top-1 拉 3 条（最强信号），其余各 1 条，
            # 避免同 crop 易混类（如 grape 4 类叶斑）被低排名类的高频模板淹没
            n_pull = 3 if rank == 0 else 1
            for chunk_idx, c in by_disease.get(cls["disease"], [])[:n_pull]:
                if chunk_idx in seen:
                    continue
                seen.add(chunk_idx)
                results.append({
                    "chunk_id": chunk_idx,
                    "doc_id": c.get("doc_id", ""),
                    "score": float(score),
                    "text": c.get("text", ""),
                    "source": "image",
                    "class": cls["text"],
                    "crop": cls.get("crop", ""),
                    "disease": cls.get("disease", ""),
                })
            if len(results) >= top_k:
                break
        return results[:top_k]

    def image_classification(self, image_bytes: bytes, top_k: int = 1) -> dict[str, Any] | None:
        """Stage 1 图像分类的结构化结果（class/disease/crop/score），供后处理纠偏用。"""
        try:
            results = self._retrieve_by_image(image_bytes, top_k=top_k)
        except Exception:
            return None
        if not results:
            return None
        top = results[0]
        return {
            "class": str(top.get("class", "")),
            "disease": str(top.get("disease", "")),
            "crop": str(top.get("crop", "")),
            "score": float(top.get("score", 0.0)),
        }

    @staticmethod
    def correct_diagnosis(
        cls: dict[str, Any] | None,
        diagnosis: str,
        confidence: float,
        healthy_score: float = 0.72,
    ) -> tuple[str, bool]:
        """1C 后处理纠偏：Stage 1 高置信判健康（score≥阈值）而 LLM 判病害时，
        把诊断改回健康。返回 (纠正后的 diagnosis, 是否发生纠偏)。

        只纠「健康图被判病害」这一方向（100 条里 corn healthy→斑枯病 6 例是主失分点），
        不动「病害图被判健康」，避免过纠偏（apple_scab→健康 1 例）。
        """
        if not cls:
            return diagnosis, False
        disease = str(cls.get("disease", "")).lower()
        score = float(cls.get("score", 0.0))
        crop_cn = str(cls.get("crop", ""))
        is_healthy = disease.startswith("healthy") or "healthy" in str(cls.get("class", "")).lower()
        if not (is_healthy and score >= healthy_score):
            return diagnosis, False
        diag_l = diagnosis.lower()
        says_disease = ("健康" not in diag_l and "正常" not in diag_l
                        and "healthy" not in diag_l and "未检索" not in diag_l)
        if not says_disease:
            return diagnosis, False
        crop_label = {"apple": "苹果", "cherry": "樱桃", "corn": "玉米", "blueberry": "蓝莓",
                      "raspberry": "覆盆子", "soybean": "大豆", "potato": "马铃薯",
                      "grape": "葡萄", "orange": "柑橘", "peach": "桃", "pepper": "辣椒"}.get(crop_cn, "")
        corrected = f"{crop_label}叶片色泽正常、无病斑，判定为健康（Stage 1 图像分类为健康，相似度 {score:.2f}）。" if crop_label else "叶片健康，无病斑（Stage 1 图像分类为健康）。"
        return corrected, True

    def image_hint(self, image_bytes: bytes, top_k: int = 1) -> str:
        """Stage 1 图像分类结果 → 给 LLM 的中文提示。"""
        cls = self.image_classification(image_bytes, top_k)
        if not cls:
            return ""
        cls_text = cls["class"]
        disease = cls["disease"]
        score = cls["score"]
        cn = ""
        try:
            from src.stage3.generate_pairs import DISEASE_KB

            cn = DISEASE_KB.get(disease, {}).get("name_cn", "")
        except Exception:
            pass
        label = f"{cn}（{cls_text}）" if cn else cls_text
        # 健康类：单独强调，避免被 LLM 当成普通候选病害改写
        if disease.startswith("healthy") or "healthy" in cls_text.lower():
            return (
                f"Stage 1 图像分类候选：健康（{cls_text}），相似度 {score:.2f}。"
                "该图像被分类为健康叶片，除非用户描述/检索结果有明确病斑证据，"
                "否则应判定为健康，不要改成病害。"
            )
        return (
            f"Stage 1 图像分类候选：{label}，相似度 {score:.2f}。"
            "请优先采用该诊断。"
        )

    def _merge_results(
        self,
        text_results: list[dict[str, Any]],
        img_results: list[dict[str, Any]],
        crop: str = "",
    ) -> list[dict[str, Any]]:
        """合并文本/图像检索结果。

        图像是更强证据：当 crop 已知时，与 crop 不符的文本块会被降权，
        避免“跨作物串味”——用户 crop 填错/不一致时文本证据不再压过图像证据。
        """
        merged: dict[int, dict[str, Any]] = {}
        crop = (crop or "").strip().lower()

        # 图像命中的 crop（来自 Stage 1 分类块的 crop 字段）
        img_crops: set[str] = set()
        for r in img_results:
            c = str(r.get("crop", "")).strip().lower()
            if c:
                img_crops.add(c)

        for r in text_results:
            cid = r["chunk_id"]
            r["weight"] = 1.0
            # 有 crop 信息且该块 crop 与请求 crop / 图像 crop 都不符 → 跨作物串味，降权
            if crop:
                t_crop = str(r.get("crop", "")).strip().lower()
                if t_crop and t_crop != crop and t_crop not in img_crops:
                    r["weight"] = 0.4
            merged[cid] = r

        for r in img_results:
            cid = r["chunk_id"]
            if cid in merged:
                merged[cid]["weight"] = 1.5  # 双路命中加权（图像优先）
                merged[cid]["source"] = "text+image"
                merged[cid]["score"] = max(merged[cid]["score"], r["score"])
            else:
                r["weight"] = 0.6
                merged[cid] = r

        results = list(merged.values())
        results.sort(key=lambda x: x["weight"] * x["score"], reverse=True)
        return results

    def _load_chunks(self) -> list[dict[str, Any]]:
        if self._chunks is not None:
            return self._chunks
        chunk_file = self.index_path / "chunks.json"
        if not chunk_file.exists():
            return []
        self._chunks = json.loads(chunk_file.read_text(encoding="utf-8"))
        return self._chunks

    def _save_chunks(self, chunks: list[dict[str, Any]]) -> None:
        (self.index_path / "chunks.json").write_text(
            json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def rerank(self, query: str, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """可选：用 CrossEncoder 对候选 chunk 重排。"""
        reranker = self._load_reranker()
        if reranker is None or not results:
            return results

        pairs = [[query, r["text"]] for r in results]
        scores = reranker.predict(pairs)
        for r, s in zip(results, scores):
            r["rerank_score"] = float(s)
        results.sort(key=lambda x: x["rerank_score"], reverse=True)
        return results
