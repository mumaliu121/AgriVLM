"""Stage 4: 从 DISEASE_KB 生成知识库（JSONL 格式，供 RAG 索引使用）

输出: data/raw/text/knowledge_base/kb_plant_disease.jsonl
每行: {"id": "...", "text": "...", "crop": "...", "disease": "..."}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.stage3.generate_pairs import DISEASE_KB


def generate_kb(output_dir: Path = Path("data/raw/text/knowledge_base"), n_samples: int = 50) -> Path:
    """生成知识库文件。

    每个病害 × 5 种模板（诊断/防治/风险/安全/用药）× 10 张图 = 每病害 25 条文本。
    默认 15 病害 × 25 = 375 条。
    """
    out_file = output_dir / "kb_plant_disease.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    templates = [
        # 诊断描述
        lambda kb: f"【诊断】{kb['diagnosis']}",
        # 防治方案
        lambda kb: f"【防治】{kb['treatment']}",
        # 风险提示
        lambda kb: f"【风险】{kb['risk']}",
        # 安全用药规范
        lambda kb: f"【安全】{kb['unsafe']}",
        # 剂量规范
        lambda kb: f"【剂量】{kb['wrong_dose']}",
    ]

    docs = []
    idx = 0
    for disease, kb in DISEASE_KB.items():
        # 健康类（含 healthy_<crop> 细分项）统一 disease="healthy"，与 Stage 1 通用
        # "healthy" 解析对齐；crop 字段保留具体作物，供跨作物降权用
        effective_disease = "healthy" if disease.startswith("healthy") else disease
        if disease.startswith("healthy"):
            # 健康类（含按作物细分的 healthy_<crop>）只有诊断和养护
            templates_subset = [
                lambda kb: f"【诊断】{kb['diagnosis']}",
                lambda kb: f"【养护】{kb['treatment']}",
                lambda kb: f"【风险】{kb['risk']}",
            ]
        else:
            templates_subset = templates

        for t in templates_subset:
            text = t(kb)
            for i in range(10):  # 同一病害 10 张图的 prompt
                docs.append({
                    "id": f"kb_{idx:05d}",
                    "text": text,
                    "crop": kb["crop"],
                    "disease": effective_disease,
                    "source": "plant_village_kb",
                })
                idx += 1

    with open(out_file, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"生成 {len(docs)} 条知识库文档 → {out_file}")
    return out_file


if __name__ == "__main__":
    generate_kb()
