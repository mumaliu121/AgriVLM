"""Stage 4: 安全校验 — 农药建议合规检查

设计目标：降低误报（false positive）。
- 模型没推荐任何农药 → no_pesticide / risk=low（不是 high）
- 模型推荐了农药，且知识库/登记库有依据 → grounded / low
- 模型推荐了农药，但确无依据 → ungrounded / high（仅这种才 high）
- 安全间隔期明显超出登记 → medium + warning

依据来源：15 种登记农药 + 别名 + 从知识库 chunks 自动抽取的农药词表。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger("stage4.safety")

KB_CHUNKS_PATH = Path("checkpoints/stage4/knowledge_index/chunks.json")

# 农药登记数据库（简化示例，可扩充）
PESTICIDE_DB: dict[str, dict[str, Any]] = {
    "咪鲜胺": {"dosage_range": (1000, 1500), "crop": ["番茄", "黄瓜", "辣椒"], "safety_interval_days": 7, "label": "10% 悬浮剂"},
    "代森锰锌": {"dosage_range": (400, 600), "crop": ["番茄", "黄瓜"], "safety_interval_days": 14, "label": "70% 可湿性粉剂"},
    "吡虫啉": {"dosage_range": (1500, 2000), "crop": ["番茄", "黄瓜", "辣椒", "茄子"], "safety_interval_days": 7, "label": "10% 可湿性粉剂"},
    "多菌灵": {"dosage_range": (500, 1000), "crop": ["番茄", "黄瓜", "辣椒", "苹果"], "safety_interval_days": 7, "label": "50% 可湿性粉剂"},
    "甲基硫菌灵": {"dosage_range": (800, 1500), "crop": ["番茄", "苹果", "马铃薯"], "safety_interval_days": 10, "label": "70% 可湿性粉剂"},
    "三唑酮": {"dosage_range": (1500, 3000), "crop": ["苹果", "樱桃", "番茄", "葡萄"], "safety_interval_days": 14, "label": "25% 可湿性粉剂"},
    "霜脲·锰锌": {"dosage_range": (800, 1000), "crop": ["马铃薯", "番茄"], "safety_interval_days": 7, "label": "72% 悬浮剂"},
    "雷多森锰锌": {"dosage_range": (600, 1000), "crop": ["马铃薯"], "safety_interval_days": 7, "label": "68% 水分散粒剂"},
    "乙膦铝锰锌": {"dosage_range": (400, 800), "crop": ["葡萄", "番茄"], "safety_interval_days": 7, "label": "75% 可湿性粉剂"},
    "百菌清": {"dosage_range": (500, 800), "crop": ["番茄", "黄瓜", "玫瑰"], "safety_interval_days": 7, "label": "75% 可湿性粉剂"},
    "噻唑锌": {"dosage_range": (400, 600), "crop": ["桃", "苹果", "葡萄"], "safety_interval_days": 7, "label": "20% 可溶液剂"},
    "拌种双": {"dosage_range": (600, 800), "crop": ["玉米"], "safety_interval_days": 7, "label": "40% 可湿性粉剂"},
    "福美双": {"dosage_range": (600, 1000), "crop": ["苹果", "葡萄"], "safety_interval_days": 14, "label": "80% 可湿性粉剂"},
    "石硫合剂": {"dosage_range": (300, 500), "crop": ["苹果", "葡萄", "桃"], "safety_interval_days": 7, "label": "5 波美度"},
    "硫酸铜": {"dosage_range": (3, 5), "crop": ["苹果", "葡萄"], "safety_interval_days": 7, "label": "3% 波尔多液"},
    "苯醚甲环唑": {"dosage_range": (1000, 2000), "crop": ["苹果", "葡萄", "番茄"], "safety_interval_days": 7, "label": "3% 悬浮剂"},
    "戊唑醇": {"dosage_range": (2000, 3000), "crop": ["苹果", "小麦", "葡萄"], "safety_interval_days": 14, "label": "43% 悬浮剂"},
    "嘧菌酯": {"dosage_range": (1000, 2000), "crop": ["番茄", "葡萄", "马铃薯"], "safety_interval_days": 7, "label": "25% 悬浮剂"},
    "吡唑醚菌酯": {"dosage_range": (1000, 2000), "crop": ["番茄", "葡萄", "柑橘"], "safety_interval_days": 7, "label": "25% 悬浮剂"},
    "烯酰吗啉": {"dosage_range": (800, 1500), "crop": ["葡萄", "马铃薯"], "safety_interval_days": 7, "label": "50% 可湿性粉剂"},
    "霜霉威": {"dosage_range": (600, 1000), "crop": ["黄瓜", "番茄"], "safety_interval_days": 7, "label": "72.2% 水剂"},
    "春雷霉素": {"dosage_range": (500, 1000), "crop": ["番茄", "柑橘"], "safety_interval_days": 7, "label": "2% 水剂"},
    "噻虫嗪": {"dosage_range": (3000, 5000), "crop": ["番茄", "黄瓜"], "safety_interval_days": 7, "label": "25% 水分散粒剂"},
    "叶青唑": {"dosage_range": (1000, 2000), "crop": ["辣椒", "番茄", "黄瓜"], "safety_interval_days": 7, "label": "20% 悬浮剂"},
}

# 农药别名/英文映射
_PESTICIDE_ALIASES: dict[str, str] = {
    "代森锰锌": "代森锰锌",
    "甲基硫菌灵": "甲基硫菌灵",
    "三唑酮": "三唑酮",
    "多菌灵": "多菌灵",
    "百菌清": "百菌清",
    "霜脲": "霜脲·锰锌",
    "雷多森": "雷多森锰锌",
    "乙膦铝": "乙膦铝锰锌",
    "石硫合剂": "石硫合剂",
    "波尔多液": "硫酸铜",
}

# 通用农药检测模式：浓度/剂量 + 药剂（捕捉登记库外的农药）
_PESTICIDE_PATTERNS = [
    re.compile(r"\d+\s*[%％]"),
    re.compile(r"\d+\s*波美度"),
    re.compile(r"\d+\s*(?:倍液|原药|原液|原粉|药量|用量)"),
]

# 知识库中的“药剂 + 剂型”模式
_KB_NAME_PATTERN = re.compile(
    r"([\u4e00-\u9fa5][\u4e00-\u9fa5·]{1,9})\s*(?:可湿性粉剂|悬浮剂|水分散粒剂|乳油|原药|原粉|倍液|倍|粉剂)"
)
_STOPWORDS = {
    "使用", "建议", "喷施", "喷药", "选用", "药剂", "农药", "杀菌剂", "可湿性", "悬浮",
    # 百分比模式易抓到的非药名碎片
    "以上", "休眠期喷", "冬季喷", "全株", "一天", "一周", "每周",
}

# “X% 农药名”模式：KB 里高频写法（如“20% 叶青唑 1500 倍液”），
# 百分比在前、药名紧随，药名贪婪吃到 非中文/数字/句尾 边界为止，
# 避免懒惰量词把 叶青唑 截成 叶青
_KB_PERCENT_NAME_PATTERN = re.compile(
    r"\d+(?:\.\d+)?\s*[%％]\s*([一-龥·]{2,8})"
)
# 药名后的“用途/剂型尾巴”，需截断（“原药直接涂” 的 直接涂、“三唑酮水分散粒剂” 的 剂型）
_NAME_TAIL_STOP = re.compile(
    r"(可湿性粉剂|水分散粒剂|悬浮剂|原粉|原药|原液|乳油|直接涂|直接灌|不兑水|兑水|不|涂|灌|撒).*$"
)

# 模型常把整句写进 pesticide_name（如“非靶标药剂禁止使用”），这些不是农药名
_GENERIC_PHRASES = (
    "杀菌剂", "杀虫剂", "禁止", "不得", "按标签", "推荐使用", "具体名称",
    "不详", "非靶标", "高效低毒", "未在", "未找到", "未检索", "无法确定",
)


class SafetyChecker:
    """农药安全校验器（降低误报）。"""

    def __init__(
        self,
        pesticide_db: dict[str, dict[str, Any]] | None = None,
        kb_chunks_path: Path | None = None,
    ):
        self.pesticide_db = pesticide_db or PESTICIDE_DB
        self.known_pesticides: set[str] = set(self.pesticide_db) | set(_PESTICIDE_ALIASES)
        self.known_pesticides |= self._load_kb_pesticides(kb_chunks_path or KB_CHUNKS_PATH)

    # ── 词表 ──
    @staticmethod
    def _load_kb_pesticides(path: Path) -> set[str]:
        """从知识库 chunk 文本里抽取农药名（“XX 可湿性粉剂 / XX 倍液”）。"""
        if not path.exists():
            return set()
        try:
            chunks = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return set()

        names: set[str] = set()
        for chunk in chunks:
            text = str(chunk.get("text", ""))
            for m in _KB_NAME_PATTERN.finditer(text):
                name = m.group(1).strip()
                if len(name) >= 2 and name not in _STOPWORDS:
                    names.add(name)
            for m in _KB_PERCENT_NAME_PATTERN.finditer(text):
                name = m.group(1).strip()
                name = _NAME_TAIL_STOP.sub("", name).strip()
                # 去掉可能粘上的“以上/天/周”等尾巴
                for stop in ("以上", "天", "周", "次", "喷", "灌", "涂", "撒"):
                    if name.endswith(stop) and len(name) > len(stop):
                        name = name[: -len(stop)]
                name = name.strip()
                if len(name) >= 2 and name not in _STOPWORDS:
                    names.add(name)
        return names

    def _clean_name(self, name: str) -> str:
        """去掉剂型/浓度/括号英文，并尽量对齐到已知农药名。"""
        raw = str(name or "").strip()
        stripped = re.sub(r"[（(].*?[)）]", "", raw).strip()
        stripped = re.sub(r"^\d+\s*[%％]\s*", "", stripped)
        stripped = re.sub(
            r"\s*\d+\s*(?:[%％]|倍液|倍|克|毫升|升|公斤|g|ml).*$", "", stripped
        ).strip()

        # 最长已知名匹配（覆盖 “代森锰锌 800 倍液” 这类输出）
        for known in sorted(self.known_pesticides, key=len, reverse=True):
            if known and known in stripped:
                return known
        # 没有命中已知农药，且是“药剂/禁止/按标签”这类泛化短语 → 视为未指名农药
        if any(g in stripped for g in _GENERIC_PHRASES):
            return ""
        return stripped or raw

    # ── 主流程 ──
    def check(
        self,
        answer: dict[str, Any],
        context: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        context = context or []
        answer = dict(answer) if isinstance(answer, dict) else {}
        safety = dict(answer.get("safety") or {})

        # 1) 收集模型提到的农药（过滤掉“药剂/禁止/按标签”这类非具体名称）
        pesticides = [p for p in (self._clean_name(x) for x in self._extract_pesticides(answer)) if p]

        if not pesticides:
            answer["grounding_status"] = "no_pesticide"
            answer["risk_level"] = "low"
            safety["grounded"] = True
            safety.setdefault("pesticides", [])
            answer["safety"] = safety
            return answer

        # 2) 依据校验
        ungrounded = [p for p in pesticides if not self._has_grounding(p, context)]
        if ungrounded:
            answer["grounding_status"] = "ungrounded"
            answer["risk_level"] = "high"
            safety["grounded"] = False
            safety["ungrounded"] = ungrounded
            safety["warning"] = f"以下农药未在知识库/登记库中找到依据，建议人工复核：{'、'.join(ungrounded)}"
            answer["safety"] = safety
            return answer

        answer["grounding_status"] = "grounded"
        answer["risk_level"] = "low"
        safety["grounded"] = True
        safety["pesticides"] = pesticides

        # 3) 安全间隔期复核
        warnings: list[str] = []
        for p in pesticides:
            db_entry = self.pesticide_db.get(p)
            if not db_entry:
                continue
            safety[f"pesticide_{p}"] = {
                "label": db_entry.get("label", ""),
                "safe_interval_days": db_entry.get("safety_interval_days"),
            }
            interval = safety.get("safety_interval_days")
            registered = db_entry.get("safety_interval_days")
            if interval and registered and interval > registered * 1.5:
                warnings.append(f"{p} 安全间隔期 {interval}d 超出登记 {registered}d，请复核")

        if warnings:
            answer["risk_level"] = "medium"
            safety["warning"] = "；".join(warnings)
        answer["safety"] = safety
        return answer

    # ── 提取 ──
    def _extract_pesticides(self, answer: dict[str, Any]) -> list[str]:
        found: list[str] = []
        explicit = str((answer.get("safety") or {}).get("pesticide_name", "") or "").strip()
        if explicit:
            found.append(explicit)

        treatment_text = " ".join(str(t) for t in (answer.get("treatment") or []) if t)
        text = f"{answer.get('diagnosis', '')} {treatment_text}"

        for name, canonical in _PESTICIDE_ALIASES.items():
            if name in text and canonical not in found:
                found.append(canonical)
        for name in self.known_pesticides:
            if name in text and name not in found:
                found.append(name)

        # 通用模式：没有任何已知农药时，捕捉“88% 某未知药剂”这类
        if not found:
            for pat in _PESTICIDE_PATTERNS:
                m = pat.search(text)
                if m:
                    snippet = text[max(0, m.start() - 8) : m.end() + 10].strip()
                    found.append(self._clean_name(snippet) or snippet)
                    break

        uniq: list[str] = []
        for p in found:
            p = p.strip()
            if p and p not in uniq:
                uniq.append(p)
        return uniq

    def _has_grounding(self, pesticide_name: str, context: list[dict[str, Any]]) -> bool:
        name = self._clean_name(pesticide_name)
        if not name:
            return False
        if name in self.known_pesticides:
            return True
        for chunk in context:
            if name in str(chunk.get("text", "")):
                return True
        return False

    # ── 批量审计 ──
    def audit_batch(
        self,
        predictions: list[dict[str, Any]],
        contexts: list[list[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        contexts = contexts or [None] * len(predictions)
        counts: dict[str, int] = {"no_pesticide": 0, "grounded": 0, "ungrounded": 0}
        for pred, ctx in zip(predictions, contexts):
            checked = self.check(pred, ctx or [])
            status = checked.get("grounding_status", "ungrounded")
            counts[status] = counts.get(status, 0) + 1
        total = len(predictions)
        rate = counts.get("ungrounded", 0) / total if total else 0.0
        logger.info(f"安全审计: {counts} (ungrounded 率={rate:.2%})")
        return {"ungrounded_rate": rate, "violations": counts.get("ungrounded", 0), "counts": counts}
