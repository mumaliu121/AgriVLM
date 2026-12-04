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
    base_model: str = "models/Qwen2.5-1.5B-Instruct"  # 基座模型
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
    max_length: int = 512


class DPOTrainer:
    """DPO 训练器（基于 trl 库 + QLoRA）。"""

    def __init__(self, config: DPOConfig):
        self.config = config

    def load_preference_data(self, jsonl_path: Path) -> list[dict[str, Any]]:
        """加载偏好对数据。"""
        pairs = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                pairs.append(json.loads(line))

        required = {"prompt", "chosen", "rejected"}
        missing_count = 0
        for p in pairs:
            missing = required - set(p.keys())
            if missing:
                missing_count += 1
                logger.warning(f"偏好对缺少字段 {missing}: {p.get('id', 'unknown')}")
        if missing_count:
            logger.warning(f"{missing_count} 条偏好对字段不完整")

        logger.info(f"加载 {len(pairs)} 条偏好对")
        return pairs

    def train(self, data_path: Path):
        """执行 DPO 训练。

        流程：
        1. 从本地基座加载 Qwen2.5-1.5B
        2. 挂载 Stage 2 LoRA adapter
        3. 在 adapter 上追加 DPO LoRA
        4. 训练
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, TaskType, get_peft_model, PeftModel
        from trl import DPOConfig as TRLDPOConfig, DPOTrainer as TRLDPOTrainer
        from datasets import Dataset
        from transformers import TrainingArguments, Trainer

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1) 加载基座（4-bit 量化）
        logger.info(f"加载基座 {self.config.base_model} ...")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model,
            quantization_config=quantization_config,
            device_map="auto",
        )
        logger.info(f"基座就绪: {model.config.model_type}")

        # 2) 合并 Stage 2 adapter 到基座权重（避免 PeftModel 嵌套问题）
        logger.info(f"合并 Stage 2 adapter: {self.config.model_name}")
        model = PeftModel.from_pretrained(model, str(self.config.model_name))
        model = model.merge_and_unload()
        logger.info(f"adapter 已合并, 当前可训练参数 = {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M")

        # 3) 在合并后的模型上加 DPO LoRA
        dpo_lora = LoraConfig(
            task_type="CAUSAL_LM",
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
        )
        model = get_peft_model(model, dpo_lora)
        model.print_trainable_parameters()
        model.enable_input_require_grads()

        tokenizer = AutoTokenizer.from_pretrained(self.config.base_model)

        # 4) 数据
        pairs = self.load_preference_data(data_path)
        dataset = Dataset.from_list(pairs)

        # 5) 训练参数
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        training_config = TRLDPOConfig(
            beta=self.config.beta,
            learning_rate=self.config.learning_rate,
            num_train_epochs=self.config.epochs,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            bf16=self.config.bf16,
            fp16=False,
            output_dir=str(output_dir),
            logging_steps=self.config.log_interval,
            save_strategy="epoch",
            report_to="none",
            max_length=self.config.max_length,
            remove_unused_columns=False,
            gradient_checkpointing=True,
            save_total_limit=2,
            # PEFT 模式：不自动创建 ref model
            precompute_ref_log_probs=False,
        )

        # 6) 7) trainer
        # PEFT DPO: model 是 PeftModel, 不需要 ref_model (Trainer 内部自动用 model 做 ref)
        trainer = TRLDPOTrainer(
            model=model,
            args=training_config,
            train_dataset=dataset,
            processing_class=tokenizer,
        )

        logger.info(f"开始 DPO 训练: beta={self.config.beta}, lr={self.config.learning_rate}")
        trainer.train()
        trainer.save_model(str(output_dir / "final"))
        logger.info(f"DPO 完成 → {output_dir / 'final'}")
        return output_dir / "final"
