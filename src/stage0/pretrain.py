"""Stage 0: 农业领域继续预训练

模型：Qwen2.5-1.5B
任务：因果语言建模（next-token prediction）
数据：2-5 亿 token 农业文本（DataMixer 混合后）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger("stage0.pretrain")


@dataclass
class PretrainConfig:
    """预训练超参数。"""
    model_name: str = "Qwen/Qwen2.5-1.5B"
    seq_len: int = 2048
    batch_size: int = 8
    learning_rate: float = 2.0e-5
    weight_decay: float = 0.01
    epochs: int = 1
    warmup_ratio: float = 0.03
    bf16: bool = True
    gradient_checkpointing: bool = True
    output_dir: Path = Path("checkpoints/stage0")
    log_interval: int = 100


def build_dataset(
    jsonl_path: Path,
    tokenizer,
    seq_len: int = 2048,
):
    """将 JSONL 文本打包为 token 张量。"""
    import json
    import torch

    texts: list[str] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            texts.append(record["text"])

    # 打包：拼接所有文本，再按 seq_len 切块
    all_tokens = []
    for text in texts:
        encoded = tokenizer(text, add_special_tokens=False).input_ids
        all_tokens.extend(encoded)

    # 按 seq_len 切块
    n_chunks = len(all_tokens) // seq_len
    logger.info(f"打包: {len(all_tokens)} tokens → {n_chunks} chunks × {seq_len}")

    chunked = [
        all_tokens[i * seq_len : (i + 1) * seq_len]
        for i in range(n_chunks)
    ]

    class _Dataset:
        def __init__(self, chunks):
            self.chunks = chunks

        def __len__(self):
            return len(self.chunks)

        def __getitem__(self, idx):
            input_ids = torch.tensor(self.chunks[idx], dtype=torch.long)
            labels = input_ids.clone()
            labels[:-1] = -100  # 只预测最后一个 token
            return {"input_ids": input_ids, "labels": labels}

    return _Dataset(chunked)


def pretrain(config: PretrainConfig, jsonl_path: Path) -> Path:
    """执行领域继续预训练。

    使用 transformers Trainer，支持 DeepSpeed 多卡。
    返回最终 checkpoint 路径。
    """
    import transformers
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        TrainingArguments,
        Trainer,
    )

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForCausalLM.from_pretrained(config.model_name)
    model.config.use_cache = False

    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    dataset = build_dataset(jsonl_path, tokenizer, config.seq_len)
    train_ds = dataset

    training_args = TrainingArguments(
        output_dir=str(config.output_dir),
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        bf16=config.bf16,
        logging_steps=config.log_interval,
        save_strategy="epoch",
        report_to="wandb",
        dataloader_num_workers=4,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
    )

    logger.info(f"开始预训练: {config.model_name}, {config.epochs} epoch(s)")
    trainer.train()
    trainer.save_model(str(config.output_dir / "final"))

    final_path = config.output_dir / "final"
    logger.info(f"预训练完成 → {final_path}")
    return final_path


def evaluate_perplexity(
    model,
    tokenizer,
    eval_texts: list[str],
    seq_len: int = 2048,
) -> float:
    """计算 held-out 文本的困惑度。"""
    import torch
    import math

    total_loss = 0.0
    total_tokens = 0

    model.eval()
    with torch.no_grad():
        for text in eval_texts:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len)
            outputs = model(**inputs, labels=inputs["input_ids"])
            total_loss += outputs.loss.item()
            total_tokens += inputs["input_ids"].numel()

    avg_loss = total_loss / len(eval_texts) if eval_texts else 0.0
    ppl = math.exp(avg_loss)
    logger.info(f"Held-out PPL: {ppl:.4f}")
    return ppl
