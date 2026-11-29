"""Stage 2: 多模态 SFT（LoRA/QLoRA）

主实验：Qwen2.5-VL-7B-Instruct
方法：冻结视觉编码器，训练 Projector + LLM LoRA
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger("stage2.sft")


@dataclass
class SFTConfig:
    """多模态 SFT 超参数。"""
    model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    method: str = "qlora"          # lora | qlora
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    )
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1.0e-4
    epochs: int = 3
    quantization_bit: int = 4      # QLoRA
    bf16: bool = True
    gradient_checkpointing: bool = True
    warmup_ratio: float = 0.05
    max_seq_len: int = 4096
    projector_enabled: bool = True
    projector_hidden_dim: int = 1024
    output_dir: Path = Path("checkpoints/stage2")
    log_interval: int = 50


class MultimodalSFT:
    """多模态 SFT 训练器。"""

    def __init__(self, config: SFTConfig):
        self.config = config

    def load_model(self):
        """加载模型 + 配置 LoRA/QLoRA。"""
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoProcessor

        load_kwargs = {}
        if self.config.method == "qlora":
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            **load_kwargs,
        )
        processor = AutoProcessor.from_pretrained(self.config.model_name)

        # LoRA 配置
        lora_config = LoraConfig(
            task_type="CAUSAL_LM",
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=self.config.target_modules,
        )
        peft_model = get_peft_model(model, lora_config)
        peft_model.print_trainable_parameters()

        return peft_model, processor

    def build_training_data(
        self,
        jsonl_path: Path,
        image_root: Path,
        processor,
    ):
        """将 JSONL 数据转为模型可训练的 tensor 格式。"""
        import torch

        records = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                records.append(r)

        # 简化：使用 HF datasets 转换
        from datasets import Dataset
        hf_ds = Dataset.from_list(records)

        def process_fn(ex):
            conversation = ex["conversations"]
            user_text = conversation[0]["value"]
            assistant_text = conversation[1]["value"]

            # Qwen2.5-VL 使用 processor 处理图像+文本
            text = user_text + "\n" + assistant_text
            imgs = []
            if ex.get("image"):
                from PIL import Image
                imgs = [Image.open(ex["image"]).convert("RGB")]

            inputs = processor(
                text=text,
                images=imgs or None,
                return_tensors="pt",
                padding="max_length",
                max_length=self.config.max_seq_len,
                truncation=True,
            )
            return {
                "input_ids": inputs["input_ids"].squeeze(0),
                "attention_mask": inputs.get("attention_mask", inputs["input_ids"].squeeze(0)).squeeze(0),
                "pixel_values": inputs.get("pixel_values"),
                "image_grid_thw": inputs.get("image_grid_thw"),
            }

        processed = hf_ds.map(process_fn, batched=False, remove_columns=hf_ds.column_names)
        logger.info(f"训练数据: {len(processed)} 条")
        return processed

    def train(self, data_path: Path, image_root: Path = Path("data/raw/images")):
        """执行 SFT 训练。"""
        from transformers import TrainingArguments, Trainer
        import torch

        model, processor = self.load_model()
        dataset = self.build_training_data(data_path, image_root, processor)

        training_args = TrainingArguments(
            output_dir=str(self.config.output_dir),
            num_train_epochs=self.config.epochs,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            warmup_ratio=self.config.warmup_ratio,
            bf16=self.config.bf16,
            gradient_checkpointing=self.config.gradient_checkpointing,
            logging_steps=self.config.log_interval,
            save_strategy="epoch",
            report_to="wandb",
            dataloader_num_workers=2,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            processing_class=processor,
        )

        logger.info(f"开始 SFT: {self.config.model_name} ({self.config.method})")
        trainer.train()
        trainer.save_model(str(self.config.output_dir / "final"))
        logger.info(f"SFT 完成 → {self.config.output_dir / 'final'}")
        return self.config.output_dir / "final"
