"""标注导出（DVC pipeline: export_annotations）

从 Label Studio 导出 JSON 转换为 SFT / DPO 训练数据。
"""

import json
from pathlib import Path


def main():
    export_path = Path("data/raw/annotations/label_studio_export.json")
    sft_out = Path("data/processed/sft_train.jsonl")
    dpo_out = Path("data/processed/dpo_pairs.jsonl")

    if not export_path.exists():
        print(f"⚠ Label Studio 导出文件不存在: {export_path}")
        print("请完成标注后导出 JSON 到该路径")
        return

    data = json.loads(export_path.read_text(encoding="utf-8"))
    print(f"导入 {len(data)} 条标注")

    # 转换为统一格式
    sft_records = []
    dpo_records = []

    for ann in data:
        sample_id = ann.get("id", "unknown")
        image = ann.get("image", "")
        label = ann.get("label", "")

        if not label:
            continue

        user_text = ann.get("question", "请诊断这张图像")
        assistant_text = ann.get("answer", "")

        sft_record = {
            "id": sample_id,
            "image": image,
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image", "image": image},
                ]},
                {"role": "assistant", "content": assistant_text},
            ],
            "meta": {
                "crop": ann.get("crop", "unknown"),
                "disease": ann.get("disease", "unknown"),
                "severity": ann.get("severity", "unknown"),
            },
        }
        sft_records.append(sft_record)

        # DPO 偏好对（如果有 good/bad 标注）
        if ann.get("good_answer") and ann.get("bad_answer"):
            dpo_record = {
                "id": sample_id,
                "prompt": user_text,
                "image": image,
                "chosen": ann["good_answer"],
                "rejected": ann["bad_answer"],
            }
            dpo_records.append(dpo_record)

    # 保存
    sft_out.parent.mkdir(parents=True, exist_ok=True)
    with open(sft_out, "w", encoding="utf-8") as f:
        for r in sft_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if dpo_records:
        with open(dpo_out, "w", encoding="utf-8") as f:
            for r in dpo_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"SFT: {len(sft_records)} 条 → {sft_out}")
    print(f"DPO: {len(dpo_records)} 条 → {dpo_out}")


if __name__ == "__main__":
    main()
