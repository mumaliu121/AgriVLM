#!/usr/bin/env python3
"""启动 AgriVLM API 服务（本地 transformers 推理）

用法:
    python -m deploy.api.serve
    python -m deploy.api.serve --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import argparse

import uvicorn


def main():
    parser = argparse.ArgumentParser(description="AgriVLM API 服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    uvicorn.run(
        "deploy.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
