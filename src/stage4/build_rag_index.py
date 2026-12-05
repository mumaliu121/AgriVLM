"""Stage 4: 构建 RAG 索引（文本空间 + Stage 1 图文共享空间）

用法:
    python -m src.stage4.build_rag_index
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.stage4.rag import DEFAULT_EMBEDDING, AgriRAG
from src.utils.logging import setup_logger, get_logger

logger = get_logger("stage4.build_index")


def build_index(
    kb_dir: Path,
    index_path: Path,
    embedding_model: str = DEFAULT_EMBEDDING,
    stage1_ckpt: Path | None = None,
) -> None:
    """加载知识库 JSONL，构建文本索引 + Stage 1 图文索引。"""
    setup_logger()
    index_path.mkdir(parents=True, exist_ok=True)

    kb_files = sorted(kb_dir.glob("*.jsonl"))
    if not kb_files:
        logger.error(f"知识库目录不存在或无 .jsonl 文件: {kb_dir}")
        sys.exit(1)

    docs: list[dict] = []
    for f in kb_files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                docs.append(json.loads(line))
    logger.info(f"加载 {len(docs)} 条知识库文档 from {len(kb_files)} 个文件")

    rag = AgriRAG(
        embedding_model=embedding_model,
        index_path=index_path,
        stage1_ckpt=stage1_ckpt,
    )
    rag.build_index(docs)

    stage1_meta = None
    try:
        rag.build_stage1_index()
        stage1_meta = {
            "checkpoint": str(rag.stage1_ckpt),
            "index": "stage1_text_index.faiss",
        }
    except FileNotFoundError as e:
        logger.warning(f"跳过 Stage 1 图文索引: {e}")

    meta = {
        "n_docs": len(docs),
        "n_chunks": len(rag._load_chunks()),
        "embedding_model": embedding_model,
        "index_path": str(index_path),
        "files": [str(f) for f in kb_files],
        "stage1": stage1_meta,
    }
    (index_path / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(f"索引元数据已保存 → {index_path / 'meta.json'}")


def test_retrieve(index_path: Path, n_queries: int = 3) -> None:
    """简单检索测试：验证文本索引可用。"""
    rag = AgriRAG(index_path=index_path)
    rag.load()

    test_queries = [
        ("tomato", "番茄叶背白粉"),
        ("apple", "苹果黑星病"),
        ("orange", "柑橘黄龙病"),
    ]
    for crop, q in test_queries[:n_queries]:
        results = rag.retrieve_text(q, crop=crop, top_k=3)
        print(f"\n[Query] {crop}: {q}")
        for r in results:
            print(f"  [{r['score']:.3f}] {r['text'][:80]}...")


if __name__ == "__main__":
    kb_dir = ROOT / "data/raw/text/knowledge_base"
    index_path = ROOT / "checkpoints/stage4/knowledge_index"
    build_index(kb_dir, index_path)
    test_retrieve(index_path)
