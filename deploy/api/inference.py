"""本地 transformers 推理后端（6GB 显存可跑 1.5B bf16）

- 默认加载 ``checkpoints/merged_agrivlm``（SFT+DPO 合并后的完整模型）
- 若不存在，回退到基座 + Stage 2/3 adapter 运行时合并
- 提供 ``chat(messages, temperature, max_new_tokens)``，供 PromptEngine 调用
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import torch

MODEL_PATH = Path(os.environ.get("AGRIVLM_MODEL_PATH", "checkpoints/merged_agrivlm"))
BASE_PATH = Path(os.environ.get("AGRIVLM_BASE_MODEL", "models/Qwen2.5-1.5B-Instruct"))

_lock = threading.Lock()
_llm: "LocalLLM | None" = None


class LocalLLM:
    def __init__(self, model_path: Path = MODEL_PATH):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_path = model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        if model_path.exists():
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
            self.model = AutoModelForCausalLM.from_pretrained(
                str(model_path), torch_dtype=dtype, device_map="auto"
            )
        else:
            self._load_with_adapters(dtype)
        self.model.eval()

    def _load_with_adapters(self, dtype) -> None:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(BASE_PATH))
        model = AutoModelForCausalLM.from_pretrained(
            str(BASE_PATH), torch_dtype=dtype, device_map="auto"
        )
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
        }


def get_llm() -> LocalLLM:
    """进程级单例，避免每次请求重复加载 3GB 权重。"""
    global _llm
    if _llm is None:
        with _lock:
            if _llm is None:
                _llm = LocalLLM()
    return _llm
