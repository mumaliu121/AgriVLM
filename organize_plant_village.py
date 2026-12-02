#!/usr/bin/env python3
"""整理 PlantVillage 数据 → 项目标准格式

当前数据布局：
  data/raw/images/plant_village/raw/color/
    ├── Apple___Apple_scab/
    ├── Apple___Black_rot/
    ├── ...（25 个类别目录）
  data/raw/images/plant_village/leaf-map.json  ← 全量 31 类映射表（键为源数据库 ID，非文件名）

输出（data/processed/plant_village/）：
  ├── manifest.json         ← 所有图像元数据（crop / disease / category_id / 相对路径）
  ├── label_map.json        ← 25 个目录名 → 数字 ID
  ├── sft_train.jsonl       ← SFT 训练数据（每 5 张取 1 条，提问不含标签）
  ├── clip_pairs.jsonl      ← CLIP 对齐数据（全量）
  └── summary.json          ← 统计摘要

用法：
    python organize_plant_village.py
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.utils.logging import setup_logger, get_logger
from src.utils.seed import set_seed

logger = get_logger("organize_pv")


# ──────────────────────────────────────────────
# 类别标准化映射
# "Apple___Apple_scab" → crop="apple", disease="apple_scab"
# ──────────────────────────────────────────────

# 目录名首段可能出现的写法 → 11 种标准作物名
CROP_ALIASES = {
    "apple": "apple",
    "blueberry": "blueberry",
    "cherry": "cherry",
    "corn": "corn",
    "maize": "corn",
    "grape": "grape",
    "orange": "orange",
    "peach": "peach",
    "pepper": "pepper",
    "potato": "potato",
    "raspberry": "raspberry",
    "soybean": "soybean",
}

CROP_CN = {
    "apple": "苹果",
    "blueberry": "蓝莓",
    "cherry": "樱桃",
    "corn": "玉米",
    "grape": "葡萄",
    "orange": "柑橘",
    "peach": "桃",
    "pepper": "甜椒",
    "potato": "马铃薯",
    "raspberry": "树莓",
    "soybean": "大豆",
}

DISEASE_CN = {
    "apple_scab": "苹果黑星病",
    "black_rot": "黑腐病",
    "cedar_apple_rust": "雪松苹果锈病",
    "powdery_mildew": "白粉病",
    "cercospora_leaf_spot_gray_leaf_spot": "尾孢叶斑病（灰斑病）",
    "common_rust": "普通锈病",
    "northern_leaf_blight": "北方叶枯病",
    "esca_black_measles": "埃斯卡病（黑麻疹病）",
    "leaf_blight_isariopsis_leaf_spot": "叶枯病（伊萨里叶斑病）",
    "haunglongbing_citrus_greening": "柑橘黄龙病",
    "bacterial_spot": "细菌性斑点病",
    "early_blight": "早疫病",
    "late_blight": "晚疫病",
}

IMG_SUFFIXES = {".jpg", ".jpeg", ".png"}


def parse_category(dir_name: str) -> dict:
    """解析 PlantVillage 目录名 → {crop, disease, is_healthy}。

    例：
        "Corn_(maize)___Common_rust_" → corn / common_rust
        "Pepper,_bell___healthy"      → pepper / healthy
    """
    head, sep, tail = dir_name.partition("___")

    # ── 作物：取首段第一个有效单词，再经别名表归一 ──
    crop_key = head.lower().replace("_", " ").replace(",", " ")
    crop_key = crop_key.split("(")[0]  # "cherry (including sour)" → "cherry "
    tokens = [t for t in re.split(r"[^a-z]+", crop_key) if t]
    crop = CROP_ALIASES.get(tokens[0], tokens[0]) if tokens else "unknown"

    # ── 病害：去掉括号、空白统一为下划线、去掉首尾多余下划线 ──
    if sep and tail.strip():
        raw = tail.strip().lower().replace("(", "").replace(")", "")
        disease = re.sub(r"[\s\-]+", "_", raw)
        disease = re.sub(r"_+", "_", disease).strip("_") or "unknown"
    else:
        disease = "unknown"

    is_healthy = disease == "healthy"
    return {
        "crop": crop,
        "disease": disease,
        "is_healthy": is_healthy,
        "full_label": dir_name,
    }


def build_label_map(categories: list[str]) -> dict[str, int]:
    """构建类别 → ID 映射（按目录名排序，保证可复现）。"""
    return {cat: i for i, cat in enumerate(sorted(categories))}


def generate_sft_record(
    img_path: str,
    crop: str,
    disease: str,
    is_healthy: bool,
    sample_id: str,
) -> dict:
    """生成一条 SFT 训练记录（用户提问不含标签，避免答案泄漏）。"""
    crop_cn = CROP_CN.get(crop, crop)
    disease_en = disease.replace("_", " ")
    disease_cn = DISEASE_CN.get(disease, disease_en)

    prompt = (
        f"这是一张{crop_cn}叶片图像。请判断其健康状况；"
        f"若存在病害，请说明病害名称并给出防治建议。"
    )

    if is_healthy:
        answer = (
            f"经分析，该{crop_cn}叶片健康，叶色均匀，未见明显病斑、霉层、"
            f"锈斑或虫害痕迹。建议保持常规水肥管理，定期巡查通风与湿度。"
        )
    else:
        answer = (
            f"根据病斑形态、颜色与分布特征，该{crop_cn}叶片最可能患有{disease_cn}"
            f"（{disease_en}）。建议：1）及时摘除病叶并带出田外销毁；"
            f"2）改善通风透光，避免叶面长时间结露；"
            f"3）选用登记药剂按标签剂量交替喷施，严格遵守安全间隔期。"
        )

    return {
        "id": sample_id,
        "image": img_path,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image", "image": img_path},
                ],
            },
            {"role": "assistant", "content": answer},
        ],
        "meta": {
            "crop": crop,
            "disease": disease,
            "is_healthy": is_healthy,
            "source": "plant_village",
        },
    }


def generate_clip_text(crop: str, disease: str, is_healthy: bool) -> str:
    """CLIP 正样本文本：一条自然语言描述。"""
    article = "an" if crop[:1] in "aeiou" else "a"
    if is_healthy:
        return f"a photo of a healthy {crop} leaf"
    return f"a photo of {article} {crop} leaf with {disease.replace('_', ' ')}"


def main():
    setup_logger()
    set_seed(42)

    pv_root = Path("data/raw/images/plant_village")
    out_dir = Path("data/processed/plant_village")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. leaf-map.json（仅作完整性提示：键为源数据库 ID，与文件名不对应） ──
    leaf_map_path = pv_root / "leaf-map.json"
    if leaf_map_path.exists():
        try:
            leaf_map = json.loads(leaf_map_path.read_text(encoding="utf-8"))
            logger.info(
                f"leaf-map.json: {len(leaf_map)} 条；键为源数据库 ID，"
                f"与图像文件名不对应，未参与合并"
            )
        except json.JSONDecodeError:
            logger.warning("leaf-map.json 解析失败，跳过")
    else:
        logger.warning("leaf-map.json 不存在，仅使用目录扫描")

    # ── 2. 扫描图像 ──
    color_dir = pv_root / "raw" / "color"
    if not color_dir.exists():
        logger.error(f"图像目录不存在: {color_dir}")
        return

    category_images: dict[str, list[Path]] = defaultdict(list)
    for cat_dir in sorted(color_dir.iterdir()):
        if not cat_dir.is_dir():
            continue
        imgs = sorted(
            p for p in cat_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMG_SUFFIXES
        )
        if not imgs:
            logger.warning(f"  {cat_dir.name}: 0 张（跳过）")
            continue
        category_images[cat_dir.name] = imgs
        logger.info(f"  {cat_dir.name}: {len(imgs)} 张")

    total_images = sum(len(v) for v in category_images.values())
    logger.info(f"总计: {total_images} 张图像, {len(category_images)} 个类别")

    # ── 3. 构建 label map ──
    label_map = build_label_map(list(category_images.keys()))
    label_map_path = out_dir / "label_map.json"
    label_map_path.write_text(
        json.dumps(label_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(f"类别映射: {len(label_map)} 类 → {label_map_path}")

    # ── 4. 生成 manifest + SFT + CLIP ──
    manifest = []
    sft_records = []
    clip_pairs = []
    # 相对 data/raw/，与 src/data/collect.py 的路径约定一致（POSIX 分隔符）
    rel_root = pv_root.parent.parent

    img_idx = 0
    for cat_name, imgs in category_images.items():
        meta = parse_category(cat_name)
        crop, disease, is_healthy = meta["crop"], meta["disease"], meta["is_healthy"]
        cat_id = label_map[cat_name]

        for img in imgs:
            img_idx += 1
            rel_path = img.relative_to(rel_root).as_posix()
            sample_id = f"pv_{img_idx:06d}"

            manifest.append({
                "id": sample_id,
                "image": rel_path,
                "crop": crop,
                "disease": disease,
                "is_healthy": is_healthy,
                "category_id": cat_id,
                "full_category": cat_name,
            })

            # SFT：每 5 张取 1 张
            if img_idx % 5 == 0:
                sft_records.append(
                    generate_sft_record(rel_path, crop, disease, is_healthy, sample_id)
                )

            # CLIP：全量
            clip_pairs.append({
                "id": sample_id,
                "image": rel_path,
                "text": generate_clip_text(crop, disease, is_healthy),
                "crop": crop,
                "disease": disease,
                "category_id": cat_id,
            })

    # ── 5. 保存 ──
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(f"Manifest: {len(manifest)} 条 → {manifest_path}")

    sft_path = out_dir / "sft_train.jsonl"
    with open(sft_path, "w", encoding="utf-8") as f:
        for r in sft_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    logger.info(f"SFT 训练数据: {len(sft_records)} 条 → {sft_path}")

    clip_path = out_dir / "clip_pairs.jsonl"
    with open(clip_path, "w", encoding="utf-8") as f:
        for p in clip_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    logger.info(f"CLIP 图文对: {len(clip_pairs)} 条 → {clip_path}")

    # ── 6. 统计摘要 ──
    disease_counts = Counter(m["disease"] for m in manifest)
    crop_counts = Counter(m["crop"] for m in manifest)
    category_counts = Counter(m["full_category"] for m in manifest)
    healthy = sum(1 for m in manifest if m["is_healthy"])

    crop_health = defaultdict(lambda: {"total": 0, "healthy": 0})
    for m in manifest:
        crop_health[m["crop"]]["total"] += 1
        if m["is_healthy"]:
            crop_health[m["crop"]]["healthy"] += 1

    summary = {
        "dataset": "plant_village",
        "total_images": len(manifest),
        "n_categories": len(label_map),
        "n_crops": len(crop_counts),
        "healthy_images": healthy,
        "diseased_images": len(manifest) - healthy,
        "healthy_rate": round(healthy / len(manifest), 4) if manifest else 0.0,
        "disease_distribution": dict(sorted(disease_counts.items(), key=lambda x: -x[1])),
        "crop_distribution": dict(sorted(crop_counts.items(), key=lambda x: -x[1])),
        "crop_health": {
            crop: {
                **v,
                "healthy_rate": round(v["healthy"] / v["total"], 4) if v["total"] else 0.0,
            }
            for crop, v in sorted(crop_health.items())
        },
        "category_distribution": dict(sorted(category_counts.items(), key=lambda x: -x[1])),
        "sft_samples": len(sft_records),
        "clip_pairs": len(clip_pairs),
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    logger.info(f"摘要:\n{json.dumps(summary, ensure_ascii=False, indent=2)}")
    logger.info("整理完成 → data/processed/plant_village/")


if __name__ == "__main__":
    main()
