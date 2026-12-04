#!/usr/bin/env python3
"""生成 Stage 0 预训练用农业领域文本

从 PlantVillage 类别 + 农药安全知识，生成结构化农业文本，
用于验证 1.5B 模型的领域预训练管线。

用法：
    python generate_stage0_text.py
"""

import json
from pathlib import Path

from src.utils.logging import setup_logger, get_logger

logger = get_logger("gen_stage0")

# ── 病害知识 ──
DISEASE_KNOWLEDGE = {
    "apple_scab": {
        "crop": "apple",
        "name_zh": "苹果黑星病",
        "pathogen": "Venturia inaequalis",
        "symptoms": "叶片出现黑褐色圆形病斑，边缘清晰，严重时叶片卷曲脱落；果实表面出现疮痂状黑褐色斑点",
        "treatment": ["修剪病枝并销毁", "冬季清园喷石硫合剂", "生长期喷代森锰锌 800 倍液"],
        "pesticide": "代森锰锌 70% 可湿性粉剂",
        "dosage": "800 倍液",
        "safety_interval_days": 14,
    },
    "apple_black_rot": {
        "crop": "apple",
        "name_zh": "苹果黑腐病",
        "pathogen": "Botryosphaeria obtusa",
        "symptoms": "果实表面出现褐色圆形病斑，果肉变软，后期出现黑色小粒点",
        "treatment": ["及时摘除病果", "加强通风降低湿度", "喷甲基硫菌灵 800 倍液"],
        "pesticide": "甲基硫菌灵 70% 可湿性粉剂",
        "dosage": "800 倍液",
        "safety_interval_days": 7,
    },
    "cedar_apple_rust": {
        "crop": "apple",
        "name_zh": "苹果锈病",
        "pathogen": "Gymnosporangium sabinae",
        "symptoms": "叶面出现橙黄色小斑点，叶背长出管状锈菌子座；果实表面有橙黄色小疱",
        "treatment": ["远离桧树等中间宿主", "喷三唑酮 1500 倍液", "冬季喷石硫合剂"],
        "pesticide": "三唑酮 75% 可湿性粉剂",
        "dosage": "1500 倍液",
        "safety_interval_days": 14,
    },
    "powdery_mildew": {
        "crop": "cherry",
        "name_zh": "白粉病",
        "pathogen": "Podosphaera clandestina",
        "symptoms": "叶面覆盖白色粉状霉层，叶缘卷曲；果实表面也有白色粉斑",
        "treatment": ["清除病残体", "喷三唑酮 2000 倍液", "增施磷钾肥增强树势"],
        "pesticide": "三唑酮 75% 可湿性粉剂",
        "dosage": "2000 倍液",
        "safety_interval_days": 7,
    },
    "common_rust": {
        "crop": "corn",
        "name_zh": "玉米普通锈病",
        "pathogen": "Puccinia sorghi",
        "symptoms": "叶面出现黄褐色圆形小疱斑，破裂后散出铁锈色孢子",
        "treatment": ["选用抗病品种", "喷三唑酮 1500 倍液", "合理密植改善通风"],
        "pesticide": "三唑酮 75% 可湿性粉剂",
        "dosage": "1500 倍液",
        "safety_interval_days": 10,
    },
    "northern_leaf_blight": {
        "crop": "corn",
        "name_zh": "玉米大斑病",
        "pathogen": "Setophoma turcica",
        "symptoms": "叶片出现灰褐色大型梭形病斑，长度可达 10-15cm",
        "treatment": ["喷代森锰锌 600 倍液", "深翻土壤减少病原", "喷丙溴膦铝 800 倍液"],
        "pesticide": "代森锰锌 70% 可湿性粉剂",
        "dosage": "600 倍液",
        "safety_interval_days": 14,
    },
    "cercospora_leaf_spot": {
        "crop": "corn",
        "name_zh": "玉米小斑病",
        "pathogen": "Bipolaris maydis",
        "symptoms": "叶面出现小型灰褐色椭圆形病斑，湿度大时病斑边缘出现黑色小点",
        "treatment": ["喷苯醚甲环唑 2000 倍液", "清除病残体深翻", "合理轮作"],
        "pesticide": "苯醚甲环唑 10% 水分散粒剂",
        "dosage": "2000 倍液",
        "safety_interval_days": 7,
    },
    "grape_black_rot": {
        "crop": "grape",
        "name_zh": "葡萄黑腐病",
        "pathogen": "Guignardia bidwellii",
        "symptoms": "果实表面出现黑褐色圆形病斑，后期整个果实干枯变黑",
        "treatment": ["及时剪除病枝", "喷代森锰锌 600 倍液", "增施磷钾肥"],
        "pesticide": "代森锰锌 70% 可湿性粉剂",
        "dosage": "600 倍液",
        "safety_interval_days": 14,
    },
    "esca_black_measles": {
        "crop": "grape",
        "name_zh": "葡萄房枯病",
        "pathogen": "Pseudomonas syringae pv. vasinfectorum",
        "symptoms": "叶片出现褐色坏死斑，边缘呈锯齿状；茎蔓变黑枯死，严重时整株死亡",
        "treatment": ["修剪病枝", "喷铜制剂 600 倍液", "加强水肥管理"],
        "pesticide": "氢氧化铜 62.5% 可湿性粉剂",
        "dosage": "600 倍液",
        "safety_interval_days": 14,
    },
    "grape_leaf_blight": {
        "crop": "grape",
        "name_zh": "葡萄霜霉病",
        "pathogen": "Plasmopara viticola",
        "symptoms": "叶面出现淡黄色不规则斑，背面长出白色霉层；湿度大时霉层呈棉絮状",
        "treatment": ["降低棚内湿度", "喷烯酰吗啉 800 倍液", "喷代森锰锌 800 倍液"],
        "pesticide": "烯酰吗啉 25% 悬浮剂",
        "dosage": "800 倍液",
        "safety_interval_days": 7,
    },
    "haunglongbing": {
        "crop": "orange",
        "name_zh": "柑橘黄龙病",
        "pathogen": "Candidatus Liberibacter asiaticus",
        "symptoms": "叶片出现黄绿相间斑驳，果实偏小、果色不均（红鼻子果）；全树逐渐枯萎",
        "treatment": ["拔除病树", "防治柑橘木虱（传播媒介）", "喷吡虫啉 1500 倍液防木虱"],
        "pesticide": "吡虫啉 10% 可湿性粉剂",
        "dosage": "1500 倍液",
        "safety_interval_days": 7,
    },
    "peach_bacterial_spot": {
        "crop": "peach",
        "name_zh": "桃细菌性斑枯病",
        "pathogen": "Xanthomonas arboricola pv. pruni",
        "symptoms": "叶片出现褐色小斑点，周围有黄色晕圈，严重时叶片干枯脱落；果实表面出现褐色圆形病斑",
        "treatment": ["喷中生菌素 1000 倍液", "修剪病枝", "雨季加强排水"],
        "pesticide": "中生菌素 3% 可溶液剂",
        "dosage": "1000 倍液",
        "safety_interval_days": 7,
    },
    "pepper_bacterial_spot": {
        "crop": "pepper",
        "name_zh": "辣椒细菌性角斑病",
        "pathogen": "Xanthomonas europaensis",
        "symptoms": "叶片出现水浸状褐色角形病斑，湿度大时病斑边缘有黄色晕圈；果实表面出现褐色凹陷斑",
        "treatment": ["喷氯氧铜 600 倍液", "轮作 2-3 年", "选用抗病品种"],
        "pesticide": "氯氧化铜 20% 悬浮剂",
        "dosage": "600 倍液",
        "safety_interval_days": 7,
    },
    "potato_early_blight": {
        "crop": "potato",
        "name_zh": "马铃薯早疫病",
        "pathogen": "Alternaria solani",
        "symptoms": "叶片出现褐色圆形病斑，边缘颜色较深呈轮纹状；块茎表面也有褐色硬斑",
        "treatment": ["喷代森锰锌 600 倍液", "清除病残体", "合理施肥避免氮肥过多"],
        "pesticide": "代森锰锌 70% 可湿性粉剂",
        "dosage": "600 倍液",
        "safety_interval_days": 14,
    },
    "potato_late_blight": {
        "crop": "potato",
        "name_zh": "马铃薯晚疫病",
        "pathogen": "Phytophthora infestans",
        "symptoms": "叶片出现水浸状大斑，边缘淡黄色，湿度大时叶背长出白色霉层；茎蔓出现褐色条斑",
        "treatment": ["喷烯酰吗啉 800 倍液", "及时清除病株", "轮作 3 年以上"],
        "pesticide": "烯酰吗啉 25% 悬浮剂",
        "dosage": "800 倍液",
        "safety_interval_days": 7,
    },
}

# 通用知识（用于混入）
GENERAL_TEXTS = [
    "农业是国民经济的基础产业。农作物病虫害防治是保障粮食安全的关键环节。",
    "农药使用应当遵循安全、合理、经济、高效、环保的原则，严格按照农药标签说明使用。",
    "作物栽培中，水肥管理、整枝打杈、病虫害综合防治是三大核心技术。",
    "温室大棚栽培时，温度管理要遵循'前低后高、前短后长'的原则。",
    "植物病害的发生与温度、湿度、品种抗性、栽培管理密切相关。",
    "合理的轮作制度可以有效降低土传病害的发生风险。",
    "生物防治是绿色农业发展的重要方向，包括天敌利用、微生物农药和植物源农药。",
    "农药安全间隔期是指最后一次施药到收获所允许的天数，是保障食品安全的重要指标。",
    "设施栽培中，通风降湿是预防霜霉病、灰霉病等病害的关键措施。",
    "作物营养诊断可通过叶片颜色、植株长势和产量指标综合判断。",
]


def generate_documents() -> list[dict]:
    """生成预训练文本记录。"""
    docs = []

    for key, info in DISEASE_KNOWLEDGE.items():
        # 病害描述文档
        doc = f"""【病害诊断】{info['name_zh']}
作物：{info['crop']}
病原：{info['pathogen']}

症状描述：
{info['symptoms']}

防治措施：
"""
        for i, t in enumerate(info["treatment"], 1):
            doc += f"{i}. {t}\n"
        doc += f"\n推荐用药：{info['pesticide']}，{info['dosage']}，安全间隔期 {info['safety_interval_days']} 天。\n"
        doc += "注意：用药必须遵守农药标签规定，注意混配禁忌和抗药性轮换。\n"

        docs.append({
            "id": f"std_{len(docs):04d}",
            "title": f"{info['crop']} {info['name_zh']}",
            "text": doc,
            "source": "disease_knowledge",
            "category": "standards",
            "crop": info["crop"],
            "disease": key,
        })

        # 问答文档
        qa_doc = f"""问：{info['crop']} 得了{info['name_zh']}怎么办？
答：{info['name_zh']}是由{info['pathogen']}引起的。主要症状为{info['symptoms']}。
防治方案：{('；'.join(info['treatment']))}。
推荐用药为{info['pesticide']}（{info['dosage']}），安全间隔期{info['safety_interval_days']}天。
请严格按照农药标签使用说明操作，并注意与其他农药的混配禁忌。"""

        docs.append({
            "id": f"qa_{len(docs):04d}",
            "title": f"{info['crop']} {info['name_zh']} 防治问答",
            "text": qa_doc,
            "source": "qa_generated",
            "category": "qa_pairs",
            "crop": info["crop"],
            "disease": key,
        })

    # 通用农业知识
    for i, text in enumerate(GENERAL_TEXTS):
        docs.append({
            "id": f"gen_{i:04d}",
            "title": "农业通用知识",
            "text": text,
            "source": "general",
            "category": "general",
        })

    return docs


def save_jsonl(docs: list[dict], out_dir: Path) -> None:
    """按类别保存 JSONL。"""
    from collections import defaultdict

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for doc in docs:
        by_cat[doc["category"]].append(doc)

    for cat, items in by_cat.items():
        sub_dir = out_dir / cat
        sub_dir.mkdir(parents=True, exist_ok=True)
        out_file = sub_dir / f"{cat}.jsonl"
        with open(out_file, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        logger.info(f"类别 '{cat}': {len(items)} 条 → {out_file}")

    logger.info(f"共生成 {len(docs)} 条预训练文本")


def main():
    setup_logger()
    out_dir = Path("data/raw/text")
    docs = generate_documents()
    save_jsonl(docs, out_dir)
    logger.info(f"Stage 0 文本数据就绪 → {out_dir}/")
    logger.info(f"类别分布: {[(d['category'], sum(1 for x in docs if x['category']==d['category'])) for d in docs]}")


if __name__ == "__main__":
    main()
