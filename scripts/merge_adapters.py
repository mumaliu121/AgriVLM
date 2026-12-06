#!/usr/bin/env python3
"""合并 Stage 2 SFT / Stage 3 DPO 的 LoRA adapter，导出完整模型目录。

vLLM / transformers 推理服务需要完整权重，不能直接加载 adapter 目录。

用法:
    python scripts/merge_adapters.py
    python scripts/merge_adapters.py --out checkpoints/merged_agrivlm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent


def merge(base_path: Path, sft_path: Path, dpo_path: Path, out_dir: Path) -> None:
    print(f"[1/3] 加载基座 {base_path}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(base_path), torch_dtype=torch.bfloat16, device_map="cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(str(base_path))

    for name, adapter in (("SFT", sft_path), ("DPO", dpo_path)):
        if not adapter.exists():
            raise FileNotFoundError(f"{name} adapter 不存在: {adapter}")
        print(f"[2/3] 合并 {name} adapter {adapter}", flush=True)
        model = PeftModel.from_pretrained(model, str(adapter))
        model = model.merge_and_unload()

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[3/3] 保存完整模型 → {out_dir}", flush=True)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))

    # transformers 5.x 把 chat template 存成单独 .jinja，且 extra_special_tokens 是 list；
    # vLLM 0.8.x 使用 transformers 4.x，统一转成 4.x 可读的形式。
    tokenizer_cfg = out_dir / "tokenizer_config.json"
    if tokenizer_cfg.exists():
        cfg = json.loads(tokenizer_cfg.read_text(encoding="utf-8"))
        if isinstance(cfg.get("extra_special_tokens"), list):
            cfg["extra_special_tokens"] = {}
        template = out_dir / "chat_template.jinja"
        if template.exists() and not cfg.get("chat_template"):
            cfg["chat_template"] = template.read_text(encoding="utf-8")
        tokenizer_cfg.write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    (out_dir / "merge_info.json").write_text(
        json.dumps(
            {
                "base": str(base_path),
                "sft_adapter": str(sft_path),
                "dpo_adapter": str(dpo_path),
                "dtype": "bfloat16",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    total_gb = sum(p.stat().st_size for p in out_dir.glob("*.safetensors")) / 1024**3
    print(f"完成，权重约 {total_gb:.2f} GB", flush=True)


def main():
    parser = argparse.ArgumentParser(description="合并 LoRA adapter")
    parser.add_argument("--base", type=str, default="models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--sft", type=str, default="checkpoints/stage2/final")
    parser.add_argument("--dpo", type=str, default="checkpoints/stage3/final")
    parser.add_argument("--out", type=str, default="checkpoints/merged_agrivlm")
    args = parser.parse_args()

    merge(ROOT / args.base, ROOT / args.sft, ROOT / args.dpo, ROOT / args.out)


if __name__ == "__main__":
    main()
