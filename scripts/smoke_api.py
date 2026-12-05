#!/usr/bin/env python3
"""API 端到端冒烟测试

前置：服务已启动（python -m deploy.api.serve --port 8000）

用法:
    python scripts/smoke_api.py
    python scripts/smoke_api.py --base-url http://127.0.0.1:8000 --image path/to.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent


def pick_image(path: str | None) -> tuple[Path, str, str]:
    """返回 (图片路径, 作物, 症状描述)。默认取验证集第一条，保证图文自洽。"""
    if path:
        return Path(path), "apple", "叶片出现黑色斑点，边缘不规则"
    val = ROOT / "data/processed/splits/clip_pairs_val.jsonl"
    if not val.exists():
        sys.exit("找不到验证集，请用 --image 指定一张图片")
    first = json.loads(val.read_text(encoding="utf-8").splitlines()[0])
    description = f"叶片出现疑似{first['disease'].replace('_', ' ')}的症状"
    return ROOT / "data/raw" / first["image"], first.get("crop", ""), description


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--image", default=None)
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    print("[1/4] GET /health")
    r = requests.get(f"{base}/health", timeout=120)
    r.raise_for_status()
    print(json.dumps(r.json(), ensure_ascii=False))

    print("[2/4] GET / (前端页面)")
    r = requests.get(f"{base}/", timeout=60)
    r.raise_for_status()
    assert "AgriVLM" in r.text, "首页内容异常"
    print(f"     OK, {len(r.text)} bytes")

    image, crop, description = pick_image(args.image)
    print(f"[3/4] POST /api/v1/diagnose ({image.name}, crop={crop})")
    with image.open("rb") as f:
        r = requests.post(
            f"{base}/api/v1/diagnose",
            files={"image": (image.name, f, "image/jpeg")},
            data={"description": description, "crop": crop},
            timeout=300,
        )
    r.raise_for_status()
    diag = r.json()
    print(json.dumps(diag, ensure_ascii=False, indent=2)[:800])
    for key in ("diagnosis", "confidence", "treatment", "risk_level", "latency_ms"):
        assert key in diag, f"缺少字段 {key}"

    print("[4/4] POST /api/v1/qa")
    r = requests.post(
        f"{base}/api/v1/qa",
        data={"description": "番茄早疫病用什么药？", "crop": "tomato"},
        timeout=300,
    )
    r.raise_for_status()
    qa = r.json()
    print(json.dumps(qa, ensure_ascii=False, indent=2)[:600])
    assert qa.get("diagnosis"), "问答结果为空"

    print("\n[OK] 冒烟通过")


if __name__ == "__main__":
    main()
