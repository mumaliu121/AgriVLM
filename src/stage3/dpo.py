"""Stage 3: DPO（Direct Preference Optimization）偏好对齐

用 2000-5000 条偏好对训练，替代完整 RLHF。
chosen = 准确、有依据、安全的回答
rejected = 漏诊、剂量错误、无引用的回答
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger("stage3.dpo")


@dataclass
class DPOConfig:
    """DPO 训练超参数。"""
    model_name: str = "checkpoints/stage2/final"  # 基于 SFT 模型继续
    reference_model: str | None = None  # 默认用 SFT 模型作 reference
    beta: float = 0.1
    learning_rate: float = 5.0e-6
    epochs: int = 1
    batch_size: int = 2
    gradient_accumulation_steps: int = 8
    bf16: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    output_dir: Path = Path("checkpoints/stage3")
    log_interval: int = 100


class DPOTrainer:
    """DPO 训练器（基于 trl 库）。"""

    def __init__(self, config: DPOConfig):
        self.config = config

    def load_preference_data(
        self,
        jsonl_path: Path,
    ) -> list[dict[str, Any]]:
        """加载偏好对数据。"""
        pairs = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                pairs.append(json.loads(line))

        # 校验格式
        required = {"prompt", "chosen", "rejected"}
        for p in pairs:
            missing = required - set(p.keys())
            if missing:
                logger.warning(f"偏好对缺少字段 {missing}: {p.get('id', 'unknown')}")

        logger.info(f"加载 {len(pairs)} 条偏好对")
        return pairs

    def train(self, data_path: Path):
        """执行 DPO 训练。"""
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, TaskType, get_peft_model
        from trl import DPOConfig as TRLDPOConfig, DPOTrainer as TRLDPOTrainer
        from datasets import Dataset
        import torch

        # 加载 SFT 模型
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=torch.bfloat16 if self.config.bf16 else torch.float32,
        )
        ref_model = AutoModelForCausalLM.from_pretrained(
            self.config.reference_model or self.config.model_name,
            torch_dtype=torch.bfloat16 if self.config.bf16 else torch.float32,
        )

        # LoRA
        lora_config = LoraConfig(
            task_type="CAUSAL_LM",
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

        tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)

        # 数据
        pairs = self.load_preference_data(data_path)
        dataset = Dataset.from_list(pairs)

        training_config = TRLDPOConfig(
            beta=self.config.beta,
            learning_rate=self.config.learning_rate,
            num_epochs=self.config.epochs,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            bf16=self.config.bf16,
            output_dir=str(self.config.output_dir),
            logging_steps=self.config.log_interval,
            save_strategy="epoch",
            report_to="wandb",
        )

        trainer = TRLDPOTrainer(
            model=model,
            ref_model=ref_model,
            args=training_config,
            train_dataset=dataset,
            tokenizer=tokenizer,
        )

        logger.info(f"开始 DPO 训练: beta={self.config.beta}, lr={self.config.learning_rate}")
        trainer.train()
        trainer.save_model(str(self.config.output_dir / "final"))
        logger.info(f"DPO 完成 → {self.config.output_dir / 'final'}")
        return self.config.output_dir / "final"
