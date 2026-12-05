"""Stage 4 RAG 索引构建（DVC pipeline: build_rag_index）

知识库 JSONL → sentence-transformers 向量 → FAISS 索引。
实际逻辑复用 ``src.stage4.build_rag_index``，保证命令行与 DVC 两条入口一致。
"""

from pathlib import Path

from src.stage4.build_rag_index import build_index


def main():
    build_index(
        kb_dir=Path("data/raw/text/knowledge_base"),
        index_path=Path("checkpoints/stage4/knowledge_index"),
    )


if __name__ == "__main__":
    main()
