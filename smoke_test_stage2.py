"""Stage 2 冒烟测试：加载 QLoRA adapter + 跑诊断 prompt"""

import os, sys
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = ROOT / "checkpoints" / "stage2" / "final"

# 1) 加载基座模型
print("[1/3] 加载基座 Qwen2.5-1.5B ...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    str(MODEL_DIR),
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
print(f"      基座就绪: {model.config.model_type}, param count = {sum(p.numel() for p in model.parameters())/1e9:.2f}B")

# 2) 合并 LoRA adapter
print("[2/3] 加载 LoRA adapter ...", flush=True)
model = PeftModel.from_pretrained(model, str(ADAPTER_DIR))
model.eval()
print(f"      adapter 已挂载, trainable params = {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M")

# 3) 跑一条诊断 prompt
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
prompt = (
    "你是一位专业的植物病害诊断专家。"
    "用户：我的番茄叶片出现黄化、叶脉间失绿，叶背有白色粉状物，这是什么病？该怎么治？"
    "诊断：\n"
)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
print("[3/3] 生成中 ...", flush=True)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print("=" * 60)
print(text)
print("=" * 60)
print("\n✅ 冒烟测试通过")
