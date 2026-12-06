"""本地 transformers 推理后端（6GB 显存可跑 1.5B bf16 / 4bit）

- 默认加载 ``checkpoints/merged_agrivlm``（SFT+DPO 合并后的完整模型）
- 若不存在，回退到基座 + Stage 2/3 adapter 运行时合并
- 提供 ``chat(messages, temperature, max_new_tokens)``，供 PromptEngine 调用

提速与量化：
- 默认 bf16（与训练一致）。
- 设环境变量 ``AGRIVLM_QUANT=4bit`` 启用 bitsandbytes 4bit：显存约 2.95GB → 1.1GB（省 63%），
  但 RTX 3060 上反量化开销大于收益，实测单条延迟反而略慢（19.5s vs 14.9s）——
  4bit 适合省显存/跑更大模型，单纯提速请用 vLLM。
- Linux + CUDA 优先用 vLLM（``python deploy/vllm/serve.py``）做连续批处理提速。
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import torch

MODEL_PATH = Path(os.environ.get("AGRIVLM_MODEL_PATH", "checkpoints/merged_agrivlm"))
BASE_PATH = Path(os.environ.get("AGRIVLM_BASE_MODEL", "models/Qwen2.5-1.5B-Instruct"))
QUANT = os.environ.get("AGRIVLM_QUANT", "").lower()  # "4bit" 或 ""

_lock = threading.Lock()
_llm: "LocalLLM | None" = None


def _quant_config():
    if QUANT != "4bit":
        return None
    try:
        from transformers import BitsAndBytesConfig
    except ImportError:
        import sys
        print("[warn] bitsandbytes 未安装，回退到 bf16", file=sys.stderr)
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


class LocalLLM:
    def __init__(self, model_path: Path = MODEL_PATH):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_path = model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        qcfg = _quant_config()
        load_kwargs = dict(torch_dtype=dtype, device_map="auto")
        if qcfg is not None:
            load_kwargs["quantization_config"] = qcfg

        if model_path.exists():
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
            self.model = AutoModelForCausalLM.from_pretrained(str(model_path), **load_kwargs)
        else:
            self._load_with_adapters(dtype, qcfg)
        self.model.eval()

    def _load_with_adapters(self, dtype, qcfg) -> None:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(BASE_PATH))
        load_kwargs = dict(torch_dtype=dtype, device_map="auto")
        if qcfg is not None:
            load_kwargs["quantization_config"] = qcfg
        model = AutoModelForCausalLM.from_pretrained(str(BASE_PATH), **load_kwargs)
        for adapter in ("checkpoints/stage2/final", "checkpoints/stage3/final"):
            if Path(adapter).exists():
                model = PeftModel.from_pretrained(model, adapter)
        self.model = model

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_new_tokens: int = 384,
    ) -> str:
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        do_sample = temperature > 0

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=max(temperature, 1e-5) if do_sample else 1.0,
                top_p=0.9 if do_sample else 1.0,
                repetition_penalty=1.05,
            )
        new_ids = out[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_ids, skip_special_tokens=True)

    def info(self) -> dict[str, Any]:
        return {
            "model_path": str(self.model_path),
            "device": self.device,
            "dtype": str(next(self.model.parameters()).dtype),
            "quant": "4bit" if QUANT == "4bit" else "none",
        }


def get_llm() -> LocalLLM:
    """进程级单例，避免每次请求重复加载 3GB 权重。"""
    global _llm
    if _llm is None:
        with _lock:
            if _llm is None:
                _llm = LocalLLM()
    return _llm
