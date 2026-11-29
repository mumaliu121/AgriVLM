#!/bin/bash
# 阶段 6: Stage 4 — RAG + Prompt + 评估
set -e
echo "▶ Stage 4: RAG + Prompt + 评估..."

python -c "
from pathlib import Path
import json

from src.stage4.rag import AgriRAG
from src.stage4.prompt_engine import PromptEngine
from src.stage4.safety import SafetyChecker
from src.stage4.eval_full import FullEvaluator

# 1. 构建 RAG 索引
print('构建知识库索引...')
knowledge_docs = []
kb_path = Path('data/raw/text/knowledge_base')
if kb_path.exists():
    for f in kb_path.glob('*.jsonl'):
        with open(f, encoding='utf-8') as fh:
            for line in fh:
                knowledge_docs.append(json.loads(line))

rag = AgriRAG(
    embedding_model='BAAI/bge-m3',
    reranker_model='BAAI/bge-reranker-v2-m3',
    index_path=Path('checkpoints/stage4/knowledge_index'),
)
if knowledge_docs:
    rag.build_index(knowledge_docs)
    print(f'索引完成: {len(knowledge_docs)} 文档')
else:
    print('⚠ 知识库为空，跳过索引构建')

# 2. 完整评估
print('运行完整评估...')
evaluator = FullEvaluator()

preds_path = Path('eval/reports/predictions.jsonl')
gts_path = Path('data/processed/test_with_gt.jsonl')

if preds_path.exists() and gts_path.exists():
    preds = [json.loads(l) for l in open(preds_path, encoding='utf-8')]
    gts = [json.loads(l) for l in open(gts_path, encoding='utf-8')]
    results = evaluator.run_full_eval(preds, gts)
    print(f'评估结果: {json.dumps(results, ensure_ascii=False)}')
else:
    print('⚠ 预测/标注文件不存在，跳过评估')
"
