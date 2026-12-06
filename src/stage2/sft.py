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


def build_sft_dataset(
    records_path: Path,
    tokenizer,
    max_seq_len: int = 512,
    exclude_ids_path: Path | None = None,
) -> Dataset:
    """将 messages JSONL 转换为 HF Dataset。

    每条记录转换为聊天模板形式：
      User: {crop} 叶片出现异常，可能患有 {disease}。请诊断。
      Assistant: {assistant_response}

    exclude_ids_path: 可选 held-out 测试 prompt 集（sft_test_prompts.jsonl），
    其中的 id 会被剔除，保证训练/评估不重叠。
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

    records = []
    with open(records_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line.strip())
            if not r.get("messages"):
                continue
            if r.get("id") in exclude_ids:
                continue
            messages = r["messages"]
            # 提取 crop/disease
            meta = r.get("meta", {})
            crop = meta.get("crop", "未知作物")
            disease = meta.get("disease", "未知病害")

            # 构建统一 conversation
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

            # 添加作物+病害上下文提示
            full_prompt = f"[系统] 你是一名作物病虫害诊断助手。\n[用户] 作物: {crop}，疑似病害: {disease}。\n{user_text}\n[助手] {assistant_text}"

            enc = tokenizer(
                full_prompt,
                truncation=True,
                max_length=max_seq_len,
                padding=False,
                return_tensors=None,
            )
            input_ids = enc["input_ids"]
            # 找出 [助手] 后第一个 token 的位置作为 labels start
            chat_start = tokenizer.encode("[助手]", add_special_tokens=False)
            labels = [-100] * len(input_ids)
            try:
                idx = input_ids.index(chat_start[0])
                labels[idx:] = input_ids[idx:]
            except ValueError:
                pass  # 没找到则全部预测

            records.append({
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": enc["attention_mask"],
            })

    logger.info(f"构建数据集: {len(records)} 条")
    return Dataset.from_list(records)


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
    dataset = build_sft_dataset(records_path, tokenizer, config.max_seq_len, exclude_ids_path)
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
        dataloader_num_workers=0,
        remove_unused_columns=False,
        optim=config.optim,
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
