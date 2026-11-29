"""Stage 4 RAG 索引构建（DVC pipeline: build_rag_index）

从知识库文档构建向量索引。
"""

import json
from pathlib import Path

from src.stage4.rag import AgriRAG


def main():
    kb_dir = Path("data/raw/text/knowledge_base")
    index_dir = Path("checkpoints/stage4/knowledge_index")
    chunks_out = Path("data/processed/rag_chunks.json")

    if not kb_dir.exists():
        print(f"⚠ 知识库目录不存在: {kb_dir}")
        return

    # 加载知识库文档
    knowledge_docs = []
    for f in kb_dir.glob("*.jsonl"):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                knowledge_docs.append(json.loads(line))

    print(f"知识库文档: {len(knowledge_docs)}")

    if not knowledge_docs:
        print("⚠ 知识库为空")
        return

    # 构建索引
    rag = AgriRAG(
        embedding_model="BAAI/bge-m3",
        reranker_model="BAAI/bge-reranker-v2-m3",
        index_path=index_dir,
    )
    rag.build_index(knowledge_docs)

    # 导出 chunks
    index_dir.mkdir(parents=True, exist_ok=True)
    chunks = rag._load_chunks()
    chunks_out.parent.mkdir(parents=True, exist_ok=True)
    chunks_out.write_text(json.dumps(chunks, ensure_ascii=False, indent=2))

    print(f"索引 → {index_dir}")
    print(f"Ch unks → {chunks_out} ({len(chunks)} chunks)")


if __name__ == "__main__":
    main()
