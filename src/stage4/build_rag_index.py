"""Stage 4: 构建 RAG 向量索引

用法:
    python -m src.stage4.build_rag_index
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.stage4.rag import AgriRAG
from src.utils.logging import setup_logger, get_logger

logger = get_logger("stage4.build_index")


def build_index(kb_dir: Path, index_path: Path) -> None:
    """加载知识库 JSONL，构建 FAISS 向量索引。"""
    setup_logger()
    index_path.mkdir(parents=True, exist_ok=True)

    # 加载 KB
    kb_files = list(kb_dir.glob("*.jsonl"))
    if not kb_files:
        logger.error(f"知识库目录不存在或无 .jsonl 文件: {kb_dir}")
        sys.exit(1)

    docs: list[dict] = []
    for f in kb_files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                docs.append(json.loads(line))
    logger.info(f"加载 {len(docs)} 条知识库文档 from {len(kb_files)} 个文件")

    # 构建索引
    rag = AgriRAG(
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        index_path=index_path,
    )
    rag.build_index(docs)

    # 保存索引元数据
    meta = {
        "n_docs": len(docs),
        "embedding_model": rag.embedding_model,
        "index_path": str(index_path),
        "files": [str(f) for f in kb_files],
    }
    (index_path / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    logger.info(f"索引元数据已保存 → {index_path / 'meta.json'}")


def test_retrieve(index_path: Path, n_queries: int = 3) -> None:
    """简单检索测试：验证索引可用。"""
    rag = AgriRAG(
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        index_path=index_path,
    )
    rag.load()

    test_queries = [
        ("番茄叶背白粉", "tomato"),
        ("苹果黑星病", "apple"),
        ("柑橘黄龙病", "orange"),
    ]
    for crop, q in test_queries[:n_queries]:
        results = rag.retrieve_text(q, crop=crop, top_k=3)
        print(f"\n[Query] {crop}: {q}")
        for r in results:
            print(f"  [{r['score']:.3f}] {r['text'][:80]}...")


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    # 切到项目根目录，避免 faiss 写文件时遇到中文绝对路径问题
    os.chdir(ROOT)
    kb_dir = Path("data/raw/text/knowledge_base")
    index_path = Path("checkpoints/stage4/knowledge_index")
    build_index(kb_dir, index_path)
    test_retrieve(index_path)
