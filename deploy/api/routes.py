"""AgriVLM API 路由"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, File, Form, Request, UploadFile

from deploy.api.schemas import DiagnosisResult

router = APIRouter()

FEEDBACK_PATH = Path("data/feedback.jsonl")


@router.post("/diagnose", response_model=DiagnosisResult)
async def diagnose(
    request: Request,
    image: UploadFile = File(...),
    description: str = Form(""),
    crop: str = Form(""),
) -> DiagnosisResult:
    """上传图像 + 文字描述 → 检索知识库 → LLM 诊断 → 安全校验。"""
    t0 = time.perf_counter()
    img_bytes = await image.read()
    if not img_bytes:
        return DiagnosisResult(diagnosis="未收到图像数据", risk_level="high")

    state = request.app.state
    context = state.rag.retrieve(img_bytes, description, crop=crop)
    hint = state.rag.image_hint(img_bytes)
    answer = state.prompt.diagnose(description, context, crop=crop, image_desc=hint)
    checked = state.safety.check(answer, context)
    checked["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return DiagnosisResult(**checked)


@router.post("/qa", response_model=DiagnosisResult)
async def qa(
    request: Request,
    description: str = Form(...),
    crop: str = Form(""),
    follow_up: str = Form(""),
) -> DiagnosisResult:
    """纯文本农技问答（可追问）。"""
    t0 = time.perf_counter()
    state = request.app.state
    context = state.rag.retrieve_text(description, crop=crop)
    answer = state.prompt.answer_question(description, crop=crop, context=context, follow_up=follow_up)
    checked = state.safety.check(answer, context)
    checked["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return DiagnosisResult(**checked)


@router.post("/feedback")
async def feedback(
    diagnosis_id: str = Form(...),
    rating: int = Form(...),  # 1-5
    comment: str = Form(""),
) -> dict:
    """用户反馈落盘，供后续构造偏好数据。"""
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "diagnosis_id": diagnosis_id,
        "rating": rating,
        "comment": comment,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with FEEDBACK_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"status": "received", "diagnosis_id": diagnosis_id}
