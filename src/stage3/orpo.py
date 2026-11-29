"""Stage 3: ORPO（Odds Ratio Preference Optimization）

ORPO 是 DPO 的简化版：
- 不需要 reference model（省显存）
- 将 SFT 损失和偏好损失合并
- 更适合显存紧张的场景
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger("stage3.orpo")


@dataclass
class ORPOConfig:
    """ORPO 超参数。"""
    model_name: str = "checkpoints/stage2/final"
    beta: float = 0.1
    lambda_sft: float = 0.5      # SFT 损失权重
    learning_rate: float = 5.0e-6
    epochs: int = 1
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    bf16: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    output_dir: Path = Path("checkpoints/stage3_orpo")
    log_interval: int = 100


class ORPOTrainer:
    """ORPO 训练器。

    损失函数：
    L = lambda_sft * L_sft(chosen)
        + lambda_orpo * log σ(β * [log σ(r_chosen - r_rejected)
                                     - log(1 - σ(r_chosen - r_rejected))])
    """

    def __init__(self, config: ORPOConfig):
        self.config = config

    def load_preference_data(
        self,
        jsonl_path: Path,
    ) -> list[dict[str, Any]]:
        pairs = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                pairs.append(json.loads(line))
        logger.info(f"加载 {len(pairs)} 条 ORPO 偏好对")
        return pairs

    def train(self, data_path: Path):
        """执行 ORPO 训练。"""
        import torch
        from torch import nn
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, TaskType, get_peft_model
        from datasets import Dataset

        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=torch.bfloat16 if self.config.bf16 else torch.float32,
        )

        lora_config = LoraConfig(
            task_type="CAUSAL_LM",
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

        tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)

        pairs = self.load_preference_data(data_path)
        dataset = Dataset.from_list(pairs)

        # ORPO 损失
        def orpo_loss(
            model,
            batch,
            beta: float = 0.1,
            lambda_sft: float = 0.5,
        ) -> torch.Tensor:
            # 计算 chosen / rejected 的对数似然
            prompt_ids = tokenizer(
                batch["prompt"], return_tensors="pt", padding=True, truncation=True
            )
            chosen_ids = tokenizer(
                batch["chosen"], return_tensors="pt", padding=True, truncation=True
            )
            rejected_ids = tokenizer(
                batch["rejected"], return_tensors="pt", padding=True, truncation=True
            )

            # SFT 损失（在 chosen 上）
            sft_outputs = model(
                input_ids=prompt_ids["input_ids"],
                labels=chosen_ids["input_ids"],
            )
            sft_loss = sft_outputs.loss

            # 计算 log odds ratio
            def log_prob(input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
                outputs = model(input_ids=input_ids, labels=labels)
                # 简化：用交叉熵近似
                return -outputs.loss

            r_chosen = log_prob(prompt_ids["input_ids"], chosen_ids["input_ids"])
            r_rejected = log_prob(prompt_ids["input_ids"], rejected_ids["input_ids"])

            # 偏好损失
            log_odds = torch.log_softmax(r_chosen - r_rejected, dim=-1)
            pref_loss = -torch.log(torch.sigmoid(log_odds)).mean()

            return lambda_sft * sft_loss + (1 - lambda_sft) * pref_loss

        # 训练循环（简化版）
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=self.config.learning_rate,
        )

        model.train()
        logger.info(f"开始 ORPO 训练")

        from torch.utils.data import DataLoader
        loader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=True)

        for epoch in range(self.config.epochs):
            total_loss = 0.0
            for step, batch in enumerate(loader):
                loss = orpo_loss(
                    model,
                    batch,
                    beta=self.config.beta,
                    lambda_sft=self.config.lambda_sft,
                )
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                total_loss += loss.item()
                if (step + 1) % self.config.log_interval == 0:
                    logger.info(f"epoch {epoch+1} step {step+1} loss={loss.item():.4f}")

            logger.info(f"epoch {epoch+1} 平均 loss: {total_loss/len(loader):.4f}")
            self.config.output_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(self.config.output_dir / f"orpo_epoch_{epoch+1}"))

        model.save_pretrained(str(self.config.output_dir / "final"))
        logger.info(f"ORPO 完成 → {self.config.output_dir / 'final'}")
        return self.config.output_dir / "final"
