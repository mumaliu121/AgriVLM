"""Stage 4: Prompt 工程

支持：
- 系统 Prompt 模板（JSON 输出约束）
- Few-shot 示例
- 链式思维（CoT）
- 结构化 JSON 解析
- 可插拔生成函数（本地 transformers / vLLM / 任意 HTTP 后端）
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

import yaml

from src.utils.logging import get_logger

logger = get_logger("stage4.prompt")

GenerateFn = Callable[[list[dict[str, str]], float, int], str]


class PromptEngine:
    """Prompt 构建与推理引擎。"""

    def __init__(
        self,
        config_path: Path | None = None,
        generate_fn: GenerateFn | None = None,
        model: Any = None,
        processor: Any = None,
        max_new_tokens: int = 384,
    ):
        config_path = config_path or Path("config/prompt_templates.yaml")
        self.templates: dict[str, Any] = yaml.safe_load(
            config_path.read_text(encoding="utf-8")
        )
        self.generate_fn = generate_fn
        self.model = model
        self.processor = processor
        self.max_new_tokens = max_new_tokens

        self.use_few_shot = True
        self.few_shot_per_disease = 3
        self.chain_of_thought = True
        self.self_consistency_samples = 1  # 服务端默认关闭，评估脚本可开启

    # ── Prompt 构建 ──
    def build_diagnosis_prompt(
        self,
        user_desc: str,
        crop: str,
        context: list[dict[str, Any]],
        image_desc: str = "",
    ) -> list[dict[str, str]]:
        system = self.templates["system_prompt"]
        few_shot = self._build_few_shot("diagnosis")
        cot = self.templates.get("chain_of_thought_template", "")

        user_content = (
            f"作物: {crop or '未知'}\n"
            f"图像描述: {image_desc or '（由 Stage 1 图像检索提供证据，见检索结果）'}\n"
            f"用户描述: {user_desc or '（无）'}\n"
            f"\n检索结果:\n{self._format_context(context)}\n"
        )
        if image_desc:
            if "健康" in image_desc and "被分类为健康" in image_desc:
                user_content += (
                    "\n注意：Stage 1 图像分类判定为【健康】。"
                    "除非检索结果有明确病斑证据且与用户描述一致，"
                    "否则诊断应为「健康」，不得改判为任何病害。"
                )
            else:
                user_content += (
                    "\n注意：上面的“图像描述”是 Stage 1 图像分类器的输出。"
                    "若其相似度 ≥ 0.5，诊断必须采用该候选病害，不得改成其他病害。\n"
                )
        if self.chain_of_thought:
            user_content += f"\n{cot}\n"

        messages = [{"role": "system", "content": system}]
        if self.use_few_shot and few_shot:
            user_content = f"示例:\n{few_shot}\n\n现在请诊断:\n{user_content}"
        messages.append({"role": "user", "content": user_content})
        return messages

    def build_qa_prompt(
        self,
        question: str,
        crop: str,
        context: list[dict[str, Any]],
        follow_up: str = "",
    ) -> list[dict[str, str]]:
        system = self.templates["system_prompt"]
        user_content = f"作物: {crop or '未知'}\n问题: {question}"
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
        description: str,
        context: list[dict[str, Any]],
        crop: str = "",
        image_desc: str = "",
    ) -> dict[str, Any]:
        if not self._has_backend():
            logger.warning("未配置生成后端，返回默认结果")
            return self._default_response()

        messages = self.build_diagnosis_prompt(description, crop, context, image_desc)
        answer = self._generate(messages, temperature=0.2)
        parsed = self._parse_json(answer) or self._fallback_from_text(answer)
        parsed["evidence"] = self._evidence(context)
        return self._normalize(parsed)

    def answer_question(
        self,
        question: str,
        crop: str = "",
        context: list[dict[str, Any]] | None = None,
        follow_up: str = "",
    ) -> dict[str, Any]:
        if not self._has_backend():
            return self._default_response()

        context = context or []
        messages = self.build_qa_prompt(question, crop, context, follow_up)
        answer = self._generate(messages, temperature=0.2)
        parsed = self._parse_json(answer) or self._fallback_from_text(answer)
        parsed["evidence"] = self._evidence(context)
        return self._normalize(parsed)

    # ── 后端 ──
    def _has_backend(self) -> bool:
        return self.generate_fn is not None or self.model is not None

    def _generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_new_tokens: int | None = None,
    ) -> str:
        max_new_tokens = max_new_tokens or self.max_new_tokens
        if self.generate_fn is not None:
            return self.generate_fn(messages, temperature, max_new_tokens)

        # 兼容旧的 model/processor 直连方式
        import torch

        inputs = self.processor(messages, return_tensors="pt", padding=True).to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                max_new_tokens=max_new_tokens,
            )
        new_ids = outputs[0, inputs["input_ids"].shape[1]:]
        return self.processor.decode(new_ids, skip_special_tokens=True)

    # ── 解析与规整 ──
    @staticmethod
    def _parse_json(text: str) -> dict[str, Any] | None:
        text = text.strip()
        # 去掉 ```json ... ``` 包裹
        fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
        if fence:
            text = fence.group(1).strip()

        try:
            obj = json.loads(text)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            pass

        start, end = text.find("{"), text.rfind("}") + 1
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start:end])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
        return None

    @staticmethod
    def _fallback_from_text(text: str) -> dict[str, Any]:
        """模型没按 JSON 输出（或被截断）时，尽量把可用字段捞出来。"""
        partial = PromptEngine._partial_json_fields(text)
        if partial.get("diagnosis"):
            return {
                "diagnosis": partial["diagnosis"],
                "confidence": partial.get("confidence", 0.3),
                "treatment": partial.get("treatment", []),
                "safety": {},
                "follow_up": partial.get("follow_up", []),
                "risk_level": partial.get("risk_level", "medium"),
            }

        first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        return {
            "diagnosis": first[:300] or "未能完成诊断",
            "confidence": 0.3,
            "treatment": [],
            "safety": {},
            "follow_up": ["请补充作物与症状细节"],
            "risk_level": "medium",
        }

    @staticmethod
    def _partial_json_fields(text: str) -> dict[str, Any]:
        """从被截断/不合法的 JSON 文本里用正则提取关键字段。"""
        out: dict[str, Any] = {}

        m = re.search(r'"diagnosis"\s*:\s*"([^"]+)"', text)
        if m:
            out["diagnosis"] = m.group(1)

        m = re.search(r'"confidence"\s*:\s*([0-9]*\.?[0-9]+)', text)
        if m:
            try:
                out["confidence"] = float(m.group(1))
            except ValueError:
                pass

        m = re.search(r'"risk_level"\s*:\s*"(low|medium|high)"', text)
        if m:
            out["risk_level"] = m.group(1)

        for key in ("treatment", "follow_up"):
            m = re.search(rf'"{key}"\s*:\s*\[(.*?)(?:\]|$)', text, re.S)
            if m:
                out[key] = [
                    s for s in re.findall(r'"([^"\n]{1,120})"', m.group(1)) if s.strip()
                ]
        return out

    @staticmethod
    def _evidence(context: list[dict[str, Any]], max_items: int = 5) -> list[str]:
        evidence = []
        for c in context[:max_items]:
            doc_id = c.get("doc_id") or ""
            chunk_id = c.get("chunk_id")
            evidence.append(f"{doc_id}#{chunk_id}" if doc_id else str(chunk_id))
        return evidence

    @staticmethod
    def _normalize(parsed: dict[str, Any]) -> dict[str, Any]:
        defaults = {
            "diagnosis": "未能完成诊断",
            "confidence": 0.0,
            "evidence": [],
            "treatment": [],
            "safety": {},
            "follow_up": [],
            "risk_level": "medium",
        }
        result = {**defaults, **parsed}
        try:
            result["confidence"] = max(0.0, min(1.0, float(result["confidence"])))
        except (TypeError, ValueError):
            result["confidence"] = 0.0
        if not isinstance(result["treatment"], list):
            result["treatment"] = [str(result["treatment"])]
        if not isinstance(result["follow_up"], list):
            result["follow_up"] = [str(result["follow_up"])]
        if not isinstance(result["safety"], dict):
            result["safety"] = {}
        if result["risk_level"] not in ("low", "medium", "high"):
            result["risk_level"] = "medium"
        return result

    @staticmethod
    def _format_context(context: list[dict[str, Any]], max_items: int = 5) -> str:
        if not context:
            return "（无检索结果）"
        lines = []
        for i, c in enumerate(context[:max_items]):
            text = str(c.get("text", ""))[:200]
            lines.append(f"[{i + 1}] {text}")
        return "\n".join(lines)

    def _build_few_shot(self, task: str) -> str:
        for t in self.templates.get("few_shot_templates", []):
            if t.get("task") == task:
                parts = [
                    f"Q: {ex['input']}\nA: {ex['output']}"
                    for ex in t.get("examples", [])[: self.few_shot_per_disease]
                ]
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
