"""Stage 0 数据采集入口（DVC pipeline: collect）

从公开数据源下载并解析农业数据到 data/raw/。
"""

import json
from pathlib import Path

from src.data.collect import DataCollector


def main():
    collector = DataCollector(Path("data/raw"))

    # 1. PlantVillage
    n = collector.download_plant_village()
    print(f"PlantVillage: {n} 张图像")

    # 2. 文本文档
    docs = collector.ingest_text_documents()
    print(f"解析文档: {len(docs)} 篇")

    # 3. 图文对
    pairs = collector.pair_image_text()
    print(f"图文对: {len(pairs)}")

    # 保存 metadata
    meta = {"images": n, "docs": len(docs), "pairs": len(pairs)}
    meta_path = Path("data/raw/metadata")
    meta_path.mkdir(parents=True, exist_ok=True)
    (meta_path / "collect_stats.json").write_text(json.dumps(meta, indent=2))
    print(f"采集统计 → {meta_path / 'collect_stats.json'}")


if __name__ == "__main__":
    main()
