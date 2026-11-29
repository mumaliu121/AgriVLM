"""AgriVLM FastAPI 主入口"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from deploy.api.routes import router
from deploy.api.schemas import HealthResponse
from src.utils.logging import setup_logger

app = FastAPI(
    title="AgriVLM",
    description="作物病虫害多模态诊断与农技问答 API",
    version="0.1.0",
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
    return HealthResponse(status="ok", version="0.1.0")
