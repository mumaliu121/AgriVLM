"""Stage 0 数据清洗入口（DVC pipeline: clean）

清洗 data/raw/ → data/processed/
"""

import json
from pathlib import Path

from src.data.clean import ImageCleaner, TextCleaner
from src.data.format import save_jsonl


def main():
    # 1. 图像清洗
    image_dir = Path("data/raw/images/plant_village")
    if image_dir.exists():
        cleaner = ImageCleaner(target_size=512)
        results = cleaner.clean_batch(image_dir)
        n_valid = sum(1 for r in results if r["valid"])
        print(f"图像清洗: {n_valid}/{len(results)} 有效")

        meta = Path("data/processed/image_meta.jsonl")
        save_jsonl(results, meta)
    else:
        print(f"⚠ 图像目录不存在: {image_dir}")

    # 2. 文本清洗
    text_dir = Path("data/raw/text")
    if text_dir.exists():
        tcleaner = TextCleaner(chunk_size=512, chunk_overlap=64)
        n_chunks = 0
        for f in text_dir.rglob("*.jsonl"):
            records = [json.loads(l) for l in open(f, encoding="utf-8")]
            chunks = []
            for r in records:
                chunks.extend(tcleaner.chunk_text(r.get("text", ""), r.get("id", "doc")))
            n_chunks += len(chunks)
            out = Path(f"data/processed/chunks/{f.stem}.jsonl")
            out.parent.mkdir(parents=True, exist_ok=True)
            save_jsonl(chunks, out)
        print(f"文本分块: {n_chunks} chunks")

    # 3. 生成训练数据（简化示例）
    sft_path = Path("data/processed/sft_train.jsonl")
    if sft_path.exists():
        records = [json.loads(l) for l in open(sft_path, encoding="utf-8")]
        print(f"SFT 数据: {len(records)} 条")

    print("数据清洗完成 → data/processed/")


if __name__ == "__main__":
    main()
