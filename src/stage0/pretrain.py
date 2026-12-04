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
    model_name: str = "models/Qwen2.5-1.5B-Instruct"
    seq_len: int = 512
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2.0e-5
    weight_decay: float = 0.01
    epochs: int = 1
    warmup_ratio: float = 0.03
    bf16: bool = True
    gradient_checkpointing: bool = True
    output_dir: Path = Path("checkpoints/stage0")
    log_interval: int = 10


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
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments,
        Trainer,
    )
    from peft import LoraConfig, TaskType, get_peft_model

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    qconfig = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        quantization_config=qconfig,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False

    # 加 LoRA，只训练少量参数
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    dataset = build_dataset(jsonl_path, tokenizer, config.seq_len)
    train_ds = dataset

    total_steps = (len(train_ds) // config.batch_size) * config.epochs
    warmup_steps = max(1, int(total_steps * config.warmup_ratio))

    training_args = TrainingArguments(
        output_dir=str(config.output_dir),
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_steps=warmup_steps,
        bf16=config.bf16,
        logging_steps=config.log_interval,
        save_strategy="epoch",
        report_to="none",
        dataloader_num_workers=0,
        optim="paged_adamw_8bit",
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
