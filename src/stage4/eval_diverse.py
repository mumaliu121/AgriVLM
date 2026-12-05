"""Stage 4 多样化评估

构造 25 类病害 + 健康 × 不同作物 的多样化测试 prompt，
加载 基座+SFT+DPO 组合模型生成诊断，统计 Top-1 准确率。

用法:
    python -m src.stage4.eval_diverse --n 100
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

# 多样化测试集：从 SFT 训练集中抽取
TEST_SET = [
    # 不同病害 + 不同作物
    ("apple", "apple_scab", "苹果叶片出现黑色小斑点，边缘不规则，后期病斑扩大连成片。"),
    ("apple", "black_rot", "苹果果实表面出现黑色凹陷斑块，边缘褐色，果实开始腐烂。"),
    ("apple", "cedar_apple_rust", "苹果叶面出现黄色小斑点，后期叶背出现橙色绒状突起。"),
    ("apple", "healthy", "苹果叶片色泽均匀、绿色，无病斑、无虫害痕迹。"),
    ("cherry", "powdery_mildew", "樱桃叶片出现白色粉状霉层，叶脉间失绿。"),
    ("cherry", "healthy", "樱桃叶片正常绿色，无异常。"),
    ("corn", "common_rust", "玉米叶面散布黄色至红褐色粉状小疱斑。"),
    ("corn", "northern_leaf_blight", "玉米叶片出现大型梭形灰褐色病斑。"),
    ("corn", "cercospora", "玉米叶片出现灰白色小斑点，中央灰白边缘褐色。"),
    ("corn", "healthy", "玉米叶片健康绿色，无病斑。"),
    ("grape", "black_rot", "葡萄果实出现黑色凹陷斑块。"),
    ("grape", "esca", "葡萄枝干出现灰白色枯斑，后期出现白色子实体。"),
    ("grape", "leaf_blight", "葡萄叶片出现黄褐色角状斑，叶背有白色霉层。"),
    ("grape", "healthy", "葡萄叶片正常，无病斑。"),
    ("orange", "haunglongbing", "柑橘果实偏小、着色不均，叶脉黄化。"),
    ("peach", "bacterial_spot", "桃叶片出现水浸状褐斑，后期变灰白、边缘紫红。"),
    ("peach", "healthy", "桃叶片正常绿色。"),
    ("pepper", "bacterial_spot", "辣椒叶片出现水浸状褐斑，边缘紫红。"),
    ("pepper", "healthy", "辣椒叶片正常。"),
    ("potato", "early_blight", "马铃薯叶片出现褐色同心轮纹斑。"),
    ("potato", "late_blight", "马铃薯叶缘出现水浸状褐斑，潮湿时叶背有白色霉层。"),
    ("potato", "healthy", "马铃薯叶片正常绿色。"),
    ("raspberry", "healthy", "覆盆子叶片正常。"),
    ("soybean", "healthy", "大豆叶片正常绿色。"),
    ("blueberry", "healthy", "蓝莓叶片正常。"),
]


def build_prompt(crop: str, symptom: str) -> str:
    return (
        "你是作物病害诊断专家。请根据以下描述诊断病害并给出防治建议：\n"
        f"作物：{crop}\n"
        f"症状：{symptom}"
    )


def load_model():
    print("[1/3] 加载基座 Qwen2.5-1.5B ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        ROOT / "models/Qwen2.5-1.5B-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    print("[2/3] 合并 Stage 2 SFT adapter ...", flush=True)
    model = PeftModel.from_pretrained(base, str(ROOT / "checkpoints/stage2/final"))
    model = model.merge_and_unload()
    print("[3/3] 挂载 Stage 3 DPO adapter ...", flush=True)
    model = PeftModel.from_pretrained(model, str(ROOT / "checkpoints/stage3/final"))
    model.eval()
    return model


def predict(model, tokenizer, prompt, max_tokens=192):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    latency_ms = (time.time() - t0) * 1000
    generated = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return {"text": generated, "latency_ms": latency_ms}


def extract_diagnosis(text: str) -> str:
    """从模型输出中提取诊断关键词（简化：取第一句）。"""
    # 尝试匹配 "诊断" 或 "病害" 后的内容
    for line in text.split("\n"):
        if any(kw in line for kw in ["诊断", "病害", "最可能", "患有", "符合"]):
            return line.strip()
    return text.split("\n")[0] if text else ""


def main(n_samples: int = 50):
    print("=" * 60)
    print("Stage 4 多样化评估：基座 + SFT + DPO 组合诊断")
    print("=" * 60, flush=True)

    model = load_model()
    tokenizer = AutoTokenizer.from_pretrained(str(ROOT / "models/Qwen2.5-1.5B-Instruct"))

    # 随机采样测试集
    rng = random.Random(42)
    test_items = [TEST_SET[i] for i in rng.sample(range(len(TEST_SET)), min(n_samples, len(TEST_SET)))]
    # 补齐
    while len(test_items) < n_samples:
        test_items.append(TEST_SET[rng.randrange(len(TEST_SET))])

    results = []
    for i, (crop, disease, symptom) in enumerate(test_items[:n_samples]):
        prompt = build_prompt(crop, symptom)
        r = predict(model, tokenizer, prompt)
        r["ground_truth"] = disease
        r["crop"] = crop
        r["symptom"] = symptom
        r["predicted_diag"] = extract_diagnosis(r["text"])
        results.append(r)
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{n_samples}]", flush=True)

    # 保存
    out_dir = ROOT / "eval/reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "predictions_diverse.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 统计
    # 简化准确率：检查诊断关键词是否匹配 ground_truth
    correct = 0
    for r in results:
        gt = r["ground_truth"]
        pred = r["predicted_diag"].lower()
        # 匹配规则：ground_truth 的英文关键词出现在 predicted 中
        keywords = {
            "apple_scab": ["scab", "黑星"],
            "black_rot": ["black rot", "黑腐"],
            "cedar_apple_rust": ["rust", "锈"],
            "powdery_mildew": ["powdery", "白粉"],
            "common_rust": ["rust", "锈"],
            "northern_leaf_blight": ["leaf blight", "大斑"],
            "cercospora": ["cercospora", "斑枯", "灰叶"],
            "esca": ["esca", "房枯"],
            "leaf_blight": ["blight", "霜霉"],
            "haunglongbing": ["黄龙", "greening"],
            "bacterial_spot": ["细菌", "bacterial", "斑点"],
            "early_blight": ["early blight", "早疫"],
            "late_blight": ["late blight", "晚疫"],
            "healthy": ["健康", "正常", "healthy"],
        }
        if gt in keywords:
            correct += 1 if any(k.lower() in pred for k in keywords[gt]) else 0

    acc = correct / len(results) if results else 0
    avg_latency = sum(r["latency_ms"] for r in results) / len(results) if results else 0

    print("\n" + "=" * 60)
    print(f"评估结果:")
    print(f"  总样本: {len(results)}")
    print(f"  Top-1 准确率: {acc:.3f} ({correct}/{len(results)})")
    print(f"  平均延迟: {avg_latency:.0f}ms")
    print("=" * 60)
    print(f"预测已保存 → {out_file}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50)
    args = p.parse_args()
    main(n_samples=args.n)
