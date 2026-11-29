"""vLLM 推理服务启动脚本"""

import argparse
import uvicorn
from vllm import LLM, SamplingParams
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Any

app = FastAPI(title="AgriVLM vLLM Service")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    temperature: float = 0.3
    max_tokens: int = 1024


class ChatResponse(BaseModel):
    answer: str
    usage: dict[str, int]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="checkpoints/stage3/final")
    parser.add_argument("--tensor-parallel", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--quantization", default="fp8")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        quantization=args.quantization,
    )

    print(f"vLLM 服务已加载: {args.model}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
