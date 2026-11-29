"""Stage 4: Prompt 工程

支持：
- 系统 Prompt 模板
- Few-shot 示例
- 链式思维（CoT）
- 结构化 JSON 输出
- 自一致性投票
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from src.utils.logging import get_logger

logger = get_logger("stage4.prompt")


class PromptEngine:
    """Prompt 构建与推理引擎。"""

    def __init__(
        self,
        config_path: Path | None = None,
        model: Any = None,
        processor: Any = None,
    ):
        config_path = config_path or Path("config/prompt_templates.yaml")
        self.templates: dict[str, Any] = yaml.safe_load(
            config_path.read_text(encoding="utf-8")
        )
        self.model = model
        self.processor = processor

        # 默认配置
        self.use_few_shot = True
        self.few_shot_per_disease = 3
        self.chain_of_thought = True
        self.self_consistency_samples = 3
        self.low_confidence_threshold = 0.5

    # ── 诊断 Prompt ──
    def build_diagnosis_prompt(
        self,
        image_desc: str,
        user_desc: str,
        crop: str,
        context: list[dict[str, Any]],
    ) -> list[dict[str, str]]:
        """构建诊断对话（messages 格式）。"""
        system = self.templates["system_prompt"]

        few_shot_context = self._build_few_shot("diagnosis")
        cot = self.templates.get("chain_of_thought_template", "")

        user_content = (
            f"作物: {crop}\n"
            f"图像描述: {image_desc}\n"
            f"用户描述: {user_desc}\n"
            f"\n检索结果:\n{self._format_context(context)}\n"
        )

        if self.chain_of_thought:
            user_content += f"\n{cot}\n"

        messages = [
            {"role": "system", "content": system},
        ]

        if self.use_few_shot and few_shot_context:
            messages.append({
                "role": "user",
                "content": f"示例:\n{few_shot_context}\n\n现在请诊断:\n{user_content}",
            })
        else:
            messages.append({"role": "user", "content": user_content})

        return messages

    # ── 问答 Prompt ──
    def build_qa_prompt(
        self,
        question: str,
        crop: str,
        context: list[dict[str, Any]],
        follow_up: str = "",
    ) -> list[dict[str, str]]:
        """构建农技问答对话。"""
        system = self.templates["system_prompt"]

        user_content = f"作物: {crop}\n问题: {question}"
        if follow_up:
            user_content += f"\n追问: {follow_up}"
        user_content += f"\n\n检索结果:\n{self._format_context(context)}"

        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ]

    # ── 推理 ──
    def diagnose(
        self,
        image_bytes: bytes,
        description: str,
        context: list[dict[str, Any]],
        crop: str = "",
    ) -> dict[str, Any]:
        """完整诊断流程：构建 Prompt → 模型推理 → 自一致性投票 → JSON 解析。"""
        if self.model is None:
            logger.warning("模型未加载，返回默认结果")
            return self._default_response()

        messages = self.build_diagnosis_prompt(
            image_desc="",
            user_desc=description,
            crop=crop,
            context=context,
        )

        # 自一致性投票
        if self.self_consistency_samples > 1:
            responses = []
            for _ in range(self.self_consistency_samples):
                resp = self._generate(messages, temperature=0.7)
                responses.append(resp)
            answer = self._majority_vote(responses)
        else:
            answer = self._generate(messages, temperature=0.3)

        # 解析 JSON
        parsed = self._parse_json(answer)
        if not parsed:
            parsed = self._default_response()

        # 补充上下文
        parsed["evidence"] = [
            f"{c.get('chunk_id', '')}#chunk"
            for c in context[:5]
        ]

        return parsed

    def answer_question(
        self,
        question: str,
        crop: str = "",
        context: list[dict[str, Any]] = None,
        follow_up: str = "",
    ) -> dict[str, Any]:
        """农技问答。"""
        if self.model is None:
            return self._default_response()

        context = context or []
        messages = self.build_qa_prompt(question, crop, context, follow_up)
        answer = self._generate(messages, temperature=0.3)
        parsed = self._parse_json(answer)
        return parsed or self._default_response()

    # ── 工具方法 ──
    def _generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.3,
        max_new_tokens: int = 1024,
    ) -> str:
        """调用模型生成文本。"""
        import torch

        inputs = self.processor(
            messages,
            return_tensors="pt",
            padding=True,
        )

        # 如果有图像，处理 pixel_values
        model = self.model
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                do_sample=temperature > 0.5,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
            )

        # 取最后一个 token 序列
        response_ids = outputs[0, inputs["input_ids"].shape[1]:]
        return self.processor.decode(response_ids, skip_special_tokens=True)

    def _majority_vote(
        self,
        responses: list[str],
    ) -> str:
        """自一致性投票：取出现次数最多的答案。"""
        from collections import Counter
        counts = Counter(responses)
        return counts.most_common(1)[0][0]

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any] | None:
        """从模型输出中提取 JSON。"""
        # 尝试直接解析
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # 尝试找 JSON 块
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass
        return None

    @staticmethod
    def _format_context(context: list[dict[str, Any]], max_items: int = 5) -> str:
        """格式化检索结果为 Prompt 可读文本。"""
        if not context:
            return "（无检索结果）"
        lines = []
        for i, c in enumerate(context[:max_items]):
            text = c.get("text", "")[:200]
            lines.append(f"[{i+1}] {text}")
        return "\n".join(lines)

    def _build_few_shot(self, task: str) -> str:
        """构建 Few-shot 示例。"""
        templates = self.templates.get("few_shot_templates", [])
        for t in templates:
            if t.get("task") == task:
                examples = t.get("examples", [])
                parts = []
                for ex in examples[:self.few_shot_per_disease]:
                    parts.append(f"Q: {ex['input']}\nA: {ex['output']}")
                return "\n---\n".join(parts)
        return ""

    @staticmethod
    def _default_response() -> dict[str, Any]:
        return {
            "diagnosis": "未能完成诊断",
            "confidence": 0.0,
            "evidence": [],
            "treatment": [],
            "safety": {},
            "follow_up": ["请补充更多作物和症状信息"],
            "risk_level": "high",
        }
