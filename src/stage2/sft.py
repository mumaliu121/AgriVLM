"""Stage 2: 多模态 SFT（LoRA/QLoRA）— 纯文本版

适配当前硬件（RTX 3060 6GB）和已有数据格式（messages）。
模型：Qwen2.5-1.5B-Instruct，4-bit QLoRA，约 850MB 显存占用。
任务：给定作物 + 图像描述 → 预测病害类别（文本分类 + 防治建议）
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)

from src.utils.logging import get_logger

logger = get_logger("stage2.sft")


@dataclass
class SFTConfig:
    """SFT 超参数（适配 6GB 显存 QLoRA）。"""
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    method: str = "qlora"           # lora | qlora
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1.0e-4
    epochs: int = 3
    quantization_bit: int = 4
    bf16: bool = True
    gradient_checkpointing: bool = True
    warmup_ratio: float = 0.05
    max_seq_len: int = 512
    output_dir: Path = Path("checkpoints/stage2")
    log_interval: int = 10
    optim: str = "paged_adamw_8bit"
    num_workers: int = 4          # DataLoader 进程数（0=主进程）
    max_steps: int = 0            # >0 时用于冒烟（覆盖 epochs）
    cache_tokenized: bool = True  # 缓存 tokenize 结果，重启跳过预处理


def build_sft_dataset(
    records_path: Path,
    tokenizer,
    max_seq_len: int = 512,
    exclude_ids_path: Path | None = None,
    cache_dir: Path | None = None,
) -> Dataset:
    """将 messages JSONL 转换为 HF Dataset（定长预 padding + 磁盘缓存）。

    性能要点：
    - 所有样本 pad 到 max_seq_len，避免 Trainer 每步做动态 padding/collate；
    - 结果以 numpy int64 列存成 Arrow，DataLoader 直接按行取，CPU 开销极小；
    - 可选缓存，重启训练无需重新 tokenize。
    """
    # 载入 held-out id 集合
    exclude_ids: set[str] = set()
    if exclude_ids_path and Path(exclude_ids_path).exists():
        for line in Path(exclude_ids_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rid = json.loads(line).get("id", "")
            if rid:
                exclude_ids.add(rid)
        logger.info(f"剔除 held-out 测试 id {len(exclude_ids)} 个")

    cache_path: Path | None = None
    if cache_dir is not None:
        tag = f"{Path(records_path).stem}_len{max_seq_len}_ex{len(exclude_ids)}"
        cache_path = Path(cache_dir) / tag
        if cache_path.exists():
            logger.info(f"加载 tokenize 缓存: {cache_path}")
            return Dataset.load_from_disk(str(cache_path))

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    chat_start = tokenizer.encode("[助手]", add_special_tokens=False)

    input_ids_list: list[list[int]] = []
    labels_list: list[list[int]] = []
    mask_list: list[list[int]] = []
    missed = 0

    with open(records_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line.strip())
            if not r.get("messages"):
                continue
            if r.get("id") in exclude_ids:
                continue
            messages = r["messages"]
            meta = r.get("meta", {})
            crop = meta.get("crop", "未知作物")
            disease = meta.get("disease", "未知病害")

            user_texts = []
            for msg in messages:
                if isinstance(msg["content"], list):
                    for item in msg["content"]:
                        if item["type"] == "text":
                            user_texts.append(item["text"])
                else:
                    user_texts.append(str(msg["content"]))

            user_text = "\n".join(user_texts)
            assistant_text = messages[-1]["content"] if messages else ""

            full_prompt = (
                f"[系统] 你是一名作物病虫害诊断助手。\n"
                f"[用户] 作物: {crop}，疑似病害: {disease}。\n{user_text}\n"
                f"[助手] {assistant_text}"
            )

            enc = tokenizer(
                full_prompt,
                truncation=True,
                max_length=max_seq_len,
                padding=False,
                return_tensors=None,
            )
            ids = list(enc["input_ids"])
            labels = [-100] * len(ids)
            try:
                idx = ids.index(chat_start[0])
                labels[idx:] = ids[idx:]
            except (ValueError, IndexError):
                missed += 1

            pad_len = max_seq_len - len(ids)
            input_ids_list.append(ids + [pad_id] * pad_len)
            labels_list.append(labels + [-100] * pad_len)
            mask_list.append(list(enc["attention_mask"]) + [0] * pad_len)

    if missed:
        logger.warning(f"{missed} 条样本未找到 [助手] 标记，labels 全为 -100")

    dataset = Dataset.from_dict({
        "input_ids": np.asarray(input_ids_list, dtype=np.int64),
        "labels": np.asarray(labels_list, dtype=np.int64),
        "attention_mask": np.asarray(mask_list, dtype=np.int64),
    })

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        dataset.save_to_disk(str(cache_path))
        logger.info(f"tokenize 缓存已保存: {cache_path}")

    logger.info(f"构建数据集: {len(dataset)} 条, 定长 {max_seq_len}")
    return dataset


def train(config: SFTConfig, records_path: Path, exclude_ids_path: Path | None = None) -> Path:
    """执行 QLoRA SFT 训练。"""
    logger.info(f"加载模型: {config.model_name}")

    # 量化配置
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

    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 添加 LoRA
    from peft import LoraConfig, TaskType, get_peft_model
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # 加载数据集（先处理，避免 LoRA 包装后内存翻倍）
    dataset = build_sft_dataset(
        records_path,
        tokenizer,
        config.max_seq_len,
        exclude_ids_path,
        cache_dir=Path("data/processed/sft_token_cache") if config.cache_tokenized else None,
    )
    logger.info(f"训练集: {len(dataset)} 条")

    # 计算 warmup steps（基于数据量和 batch）
    total_steps = (len(dataset) // config.batch_size) * config.epochs
    warmup_steps = max(1, int(total_steps * config.warmup_ratio))

    training_args = TrainingArguments(
        output_dir=str(config.output_dir),
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_steps=warmup_steps,
        bf16=config.bf16,
        gradient_checkpointing=config.gradient_checkpointing,
        logging_steps=config.log_interval,
        save_strategy="epoch",
        report_to="none",
        dataloader_num_workers=config.num_workers,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=config.num_workers > 0,
        remove_unused_columns=False,
        optim=config.optim,
        max_steps=config.max_steps if config.max_steps > 0 else -1,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    logger.info(f"开始训练: {config.model_name}, {config.epochs} epochs")
    trainer.train()

    # 保存
    save_dir = config.output_dir / "final"
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    logger.info(f"SFT 完成 → {save_dir}")
    return save_dir
