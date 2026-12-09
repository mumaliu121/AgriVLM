"""Stage 4 端到端评估矩阵

一次跑完三层指标并落 JSON：
1. Stage 1 held-out 图文检索：Top-1 / Top-5 / macro-F1
2. RAG 检索：图像→知识 hit@5、中文问句→知识 hit@5
3. LLM 诊断：关键词准确率、安全 grounding、延迟（avg / P95）

用法:
    python -m src.stage4.eval_pipeline --llm-n 20
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

VAL_PAIRS = ROOT / "data/processed/splits/clip_pairs_val.jsonl"
REPORT = ROOT / "eval/reports/stage4_eval.json"

# 与 eval_diverse 相同的中文测试集（作物, 病害, 症状）
TEST_SET = [
    ("apple", "apple_scab", "苹果叶片出现黑色小斑点，边缘不规则，后期病斑扩大连成片。"),
    ("apple", "black_rot", "苹果果实表面出现黑色凹陷斑块，边缘褐色，果实开始腐烂。"),
    ("apple", "cedar_apple_rust", "苹果叶面出现黄色小斑点，后期叶背出现橙色绒状突起。"),
    ("apple", "healthy", "苹果叶片色泽均匀、绿色，无病斑、无虫害痕迹。"),
    ("cherry", "powdery_mildew", "樱桃叶片出现白色粉状霉层，叶脉间失绿。"),
    ("corn", "common_rust", "玉米叶面散布黄色至红褐色粉状小疱斑。"),
    ("corn", "northern_leaf_blight", "玉米叶片出现大型梭形灰褐色病斑。"),
    ("corn", "cercospora", "玉米叶片出现灰白色小斑点，中央灰白边缘褐色。"),
    ("grape", "esca", "葡萄枝干出现灰白色枯斑，后期出现白色子实体。"),
    ("grape", "leaf_blight", "葡萄叶片出现黄褐色角状斑，叶背有白色霉层。"),
    ("orange", "haunglongbing", "柑橘果实偏小、着色不均，叶脉黄化。"),
    ("peach", "bacterial_spot", "桃叶片出现水浸状褐斑，后期变灰白、边缘紫红。"),
    ("pepper", "bacterial_spot", "辣椒叶片出现水浸状褐斑，边缘紫红。"),
    ("potato", "early_blight", "马铃薯叶片出现褐色同心轮纹斑。"),
    ("potato", "late_blight", "马铃薯叶缘出现水浸状褐斑，潮湿时叶背有白色霉层。"),
    ("potato", "healthy", "马铃薯叶片正常绿色。"),
    ("raspberry", "healthy", "覆盆子叶片正常。"),
    ("soybean", "healthy", "大豆叶片正常绿色。"),
    ("blueberry", "healthy", "蓝莓叶片正常。"),
    ("grape", "black_rot", "葡萄果实出现黑色凹陷斑块。"),
]

KEYWORDS = {
    "apple_scab": ["scab", "黑星"],
    "black_rot": ["black rot", "黑腐"],
    "cedar_apple_rust": ["rust", "锈"],
    "powdery_mildew": ["powdery", "白粉"],
    "common_rust": ["rust", "锈"],
    "northern_leaf_blight": ["leaf blight", "大斑"],
    "cercospora": ["cercospora", "斑枯", "灰叶"],
    "esca": ["esca", "房枯"],
    "leaf_blight": ["blight", "霜霉"],
    "haunglongbing": ["黄龙", "greening", "huanglongbing"],
    "bacterial_spot": ["细菌", "bacterial", "斑点"],
    "early_blight": ["early blight", "早疫"],
    "late_blight": ["late blight", "晚疫"],
    "healthy": ["健康", "正常", "healthy"],
}


def stage1_metrics() -> dict:
    from src.stage1.eval_clip import evaluate

    return evaluate(
        VAL_PAIRS,
        ROOT / "checkpoints/stage1/clip_align_final.pt",
        ROOT / "data/raw",
        batch_size=64,
    )


def rag_metrics(rag, n_images: int = 200, n_texts: int | None = None) -> dict:
    import torch

    val = [json.loads(line) for line in VAL_PAIRS.read_text(encoding="utf-8").splitlines()]
    rng = random.Random(42)
    rng.shuffle(val)
    img_sample = val[:n_images]

    chunks = rag._load_chunks()
    kb_diseases = {c.get("disease", "") for c in chunks} - {""}

    img_hits = 0
    for p in img_sample:
        gold = rag._resolve_disease(p["disease"], kb_diseases)
        img_bytes = (ROOT / "data/raw" / p["image"]).read_bytes()
        results = rag._retrieve_by_image(img_bytes, top_k=5)
        got = {chunks[r["chunk_id"]]["disease"] for r in results}
        img_hits += gold in got

    torch.cuda.empty_cache()

    texts = TEST_SET if n_texts is None else TEST_SET[:n_texts]
    text_hits = 0
    for crop, disease, symptom in texts:
        gold = rag._resolve_disease(disease, kb_diseases)
        results = rag.retrieve_text(symptom, crop=crop, top_k=5)
        got = {chunks[r["chunk_id"]]["disease"] for r in results}
        text_hits += gold in got

    return {
        "image": {"n": len(img_sample), "hit_at_5": img_hits / max(len(img_sample), 1)},
        "text": {"n": len(texts), "hit_at_5": text_hits / max(len(texts), 1)},
    }


def llm_metrics(n: int = 20, held_out: bool = True) -> dict:
    from deploy.api.inference import LocalLLM
    from src.stage4.prompt_engine import PromptEngine
    from src.stage4.rag import AgriRAG
    from src.stage4.safety import SafetyChecker

    rag = AgriRAG()
    rag.load()
    llm = LocalLLM()
    prompt = PromptEngine(generate_fn=llm.chat)
    safety = SafetyChecker()

    rng = random.Random(42)
    items: list[dict] = []
    source = "built-in TEST_SET (text only)"
    if held_out:
        held_out_path = ROOT / "data/processed/splits/sft_test_prompts.jsonl"
        if held_out_path.exists():
            held = [json.loads(l) for l in held_out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            # held-out prompt 是“这是xx图像…”，不含症状文本，必须走图像检索
            id2image: dict[str, str] = {}
            pairs_path = ROOT / "data/processed/plant_village/clip_pairs.jsonl"
            if pairs_path.exists():
                for line in pairs_path.read_text(encoding="utf-8").splitlines():
                    p = json.loads(line)
                    id2image[p["id"]] = p.get("image", "")
            for h in held:
                items.append({
                    "crop": h.get("crop", ""),
                    "disease": h.get("gold", h.get("disease", "")),
                    "prompt": h.get("prompt", ""),
                    "image": id2image.get(h.get("id", ""), ""),
                })
            source = f"held-out {held_out_path.name} ({len(items)}, image mode)"
    if not items:
        items = [
            {"crop": c, "disease": d, "prompt": s, "image": ""} for c, d, s in TEST_SET
        ]
    rng.shuffle(items)
    items = items[:n]

    rows = []
    for idx, item in enumerate(items, 1):
        crop, disease, symptom = item["crop"], item["disease"], item["prompt"]
        t0 = time.perf_counter()
        hint = ""
        if item["image"]:
            img_bytes = (ROOT / "data/raw" / item["image"]).read_bytes()
            context = rag.retrieve(img_bytes, symptom, crop=crop)
            hint = rag.image_hint(img_bytes)
        else:
            context = rag.retrieve_text(symptom, crop=crop, top_k=5)
        answer = prompt.diagnose(symptom, context, crop=crop, image_desc=hint)
        checked = safety.check(answer, context)
        # 1C 后处理纠偏：Stage 1 高置信判健康而 LLM 判病害时改回健康
        corrected = False
        if item["image"]:
            img_cls = rag.image_classification(img_bytes)
            new_diag, corrected = AgriRAG.correct_diagnosis(img_cls, checked.get("diagnosis", ""), checked.get("confidence", 0.0))
            if corrected:
                checked["diagnosis"] = new_diag
                checked["confidence"] = 0.85
        latency = (time.perf_counter() - t0) * 1000

        text = (checked.get("diagnosis", "") + " " + " ".join(checked.get("treatment", []))).lower()
        keywords = KEYWORDS.get(disease) or next(
            (v for k, v in KEYWORDS.items() if disease.startswith(k)), [disease.replace("_", " ")]
        )
        correct = any(k.lower() in text for k in keywords)
        rows.append({
            "crop": crop,
            "gold": disease,
            "diagnosis": checked.get("diagnosis", ""),
            "correct": bool(correct),
            "corrected": corrected,
            "confidence": checked.get("confidence", 0.0),
            "grounding_status": checked.get("grounding_status", "unknown"),
            "risk_level": checked.get("risk_level", "medium"),
            "latency_ms": latency,
            "mode": "image" if item["image"] else "text",
        })
        if idx % 10 == 0:
            done = sum(r["correct"] for r in rows) / idx
            print(
                f"      {idx}/{len(items)} acc={done:.3f} 最近 {latency / 1000:.1f}s",
                flush=True,
            )

    latencies = sorted(r["latency_ms"] for r in rows)
    p95 = latencies[max(0, int(len(latencies) * 0.95) - 1)] if latencies else 0.0
    risk = Counter(r["risk_level"] for r in rows)
    grounding = Counter(r["grounding_status"] for r in rows)

    return {
        "n": len(rows),
        "accuracy": sum(r["correct"] for r in rows) / max(len(rows), 1),
        "avg_latency_ms": sum(latencies) / max(len(latencies), 1),
        "p95_latency_ms": p95,
        "risk_counts": dict(risk),
        "grounding_counts": dict(grounding),
        "test_source": source,
        "held_out": held_out and source.startswith("held-out"),
        "backend": llm.info(),
        "samples": rows,
    }


def main():
    parser = argparse.ArgumentParser(description="Stage 4 端到端评估")
    parser.add_argument("--llm-n", type=int, default=20)
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--reuse", action="store_true", help="复用已有报告中的 stage1/rag 指标")
    parser.add_argument("--out", type=str, default=str(REPORT))
    args = parser.parse_args()

    report: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "val_pairs": str(VAL_PAIRS),
    }

    if args.reuse and Path(args.out).exists():
        previous = json.loads(Path(args.out).read_text(encoding="utf-8"))
        report["stage1"] = previous.get("stage1")
        report["rag"] = previous.get("rag")
        print("[1/3] 复用已有 Stage 1 / RAG 指标", flush=True)
    else:
        print("[1/3] Stage 1 held-out 检索指标 ...", flush=True)
        report["stage1"] = stage1_metrics()
        print(f"      Top-1={report['stage1']['top1']:.4f} macro-F1={report['stage1']['macro_f1']:.4f}")

        from src.stage4.rag import AgriRAG

        print("[2/3] RAG 检索 hit@5 ...", flush=True)
        rag = AgriRAG()
        rag.load()
        report["rag"] = rag_metrics(rag)
        print(f"      image={report['rag']['image']['hit_at_5']:.3f} text={report['rag']['text']['hit_at_5']:.3f}")

    if not args.skip_llm:
        print(f"[3/3] LLM 诊断 {args.llm_n} 条 ...", flush=True)
        rag = None
        report["llm"] = llm_metrics(args.llm_n)
        print(
            f"      acc={report['llm']['accuracy']:.3f} "
            f"P95={report['llm']['p95_latency_ms']:.0f}ms "
            f"risk={report['llm']['risk_counts']}"
        )
    else:
        report["llm"] = None

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告 → {out}")


if __name__ == "__main__":
    main()
