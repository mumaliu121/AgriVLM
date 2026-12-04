"""Stage 4 评估：生成预测 + 计算指标

用法：
    python -m src.stage4.eval
    或
    python run_stage4_eval.py --n 100
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ROOT = Path(__file__).resolve().parent.parent.parent
import sys
sys.path.insert(0, str(ROOT))


def load_model():
    """加载基座 + Stage 2 SFT adapter（合并）+ Stage 3 DPO adapter"""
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


def predict(model, tokenizer, prompt: str, max_tokens: int = 256, temperature: float = 0.0) -> dict:
    """生成诊断，返回 {text, latency_ms}"""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=(temperature > 0),
            temperature=temperature if temperature > 0 else 1.0,
            top_p=0.9 if temperature > 0 else 1.0,
        )
    latency_ms = (time.time() - t0) * 1000
    generated = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return {"text": generated, "latency_ms": latency_ms}


def main(n_samples: int = 100):
    print("=" * 60)
    print("Stage 4 评估：基座 + SFT + DPO 组合诊断")
    print("=" * 60, flush=True)

    model = load_model()
    tokenizer = AutoTokenizer.from_pretrained(str(ROOT / "models/Qwen2.5-1.5B-Instruct"))

    # 构造测试 prompt（来自 SFT 训练集的 prompt 模板）
    prompt = (
        "你是作物病害诊断专家。请根据以下描述诊断病害并给出防治建议：\n"
        "症状：叶片出现黄化、叶脉间失绿，叶背有白色粉状物。\n"
        "作物：番茄"
    )

    results = []
    for i in range(n_samples):
        r = predict(model, tokenizer, prompt, max_tokens=192, temperature=0.0)
        results.append(r)
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{n_samples}] 完成", flush=True)

    # 保存
    out_dir = ROOT / "eval/reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "predictions.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for i, r in enumerate(results):
            f.write(json.dumps({"id": i, **r}, ensure_ascii=False) + "\n")

    # 打印第一条
    print("\n" + "=" * 60)
    print(f"样例输出 (id=0, latency={results[0]['latency_ms']:.0f}ms):")
    print("=" * 60)
    print(results[0]["text"])
    print(f"\n保存 {n_samples} 条预测 → {out_file}")


if __name__ == "__main__":
    main(n_samples=50)
