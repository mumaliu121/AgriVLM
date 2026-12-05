"""AgriVLM FastAPI 主入口"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from deploy.api.routes import router
from deploy.api.schemas import HealthResponse
from src.stage4.prompt_engine import PromptEngine
from src.stage4.rag import AgriRAG
from src.stage4.safety import SafetyChecker
from src.utils.logging import get_logger, setup_logger

logger = get_logger("api.main")
START_TIME = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时加载一次模型/索引，进程内复用。"""
    setup_logger()
    started = time.time()

    rag = AgriRAG()
    rag.load()
    if rag._index is None:
        logger.warning("RAG 索引未找到，将退化为无检索上下文；请先运行 python run_stage4.py")
    app.state.rag = rag

    try:
        from deploy.api.inference import get_llm

        llm = get_llm()
        app.state.prompt = PromptEngine(generate_fn=llm.chat)
        app.state.llm_info = llm.info()
    except Exception as e:  # 模型缺失时仍允许 /health 与文档访问
        logger.error(f"推理模型加载失败: {e}")
        app.state.prompt = PromptEngine()
        app.state.llm_info = {"error": str(e)}

    app.state.safety = SafetyChecker()
    logger.info(f"API 就绪，初始化耗时 {time.time() - started:.1f}s")
    yield
    app.state.rag = None
    app.state.prompt = None


app = FastAPI(
    title="AgriVLM",
    description="作物病虫害多模态诊断与农技问答 API",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version="0.2.0",
        model=getattr(app.state, "llm_info", None),
    )


_frontend = Path(__file__).resolve().parent.parent / "frontend"
if _frontend.exists():
    app.mount("/", StaticFiles(directory=str(_frontend), html=True), name="frontend")
