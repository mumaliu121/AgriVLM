"""AgriVLM API 路由"""

from fastapi import APIRouter, UploadFile, File, Form
from pydantic import BaseModel
from typing import Any

from src.stage4.rag import AgriRAG
from src.stage4.prompt_engine import PromptEngine
from src.stage4.safety import SafetyChecker

router = APIRouter()


class DiagnoseRequest(BaseModel):
    image: str  # base64 或文件路径
    description: str = ""
    crop: str = ""


class QAResponse(BaseModel):
    diagnosis: str
    confidence: float
    evidence: list[str]
    treatment: list[str]
    safety: dict[str, Any]
    follow_up: list[str]
    risk_level: str


@router.post("/diagnose", response_model=QAResponse)
async def diagnose(
    image: UploadFile = File(...),
    description: str = Form(""),
    crop: str = Form(""),
) -> QAResponse:
    """上传图像 + 文字描述 → 病害/虫害诊断。"""
    rag = AgriRAG()
    prompt = PromptEngine()
    safety = SafetyChecker()

    # 1. 读取图像
    img_bytes = await image.read()

    # 2. 检索相关文档
    context = rag.retrieve(img_bytes, description, crop=crop)

    # 3. Prompt 生成
    answer = prompt.diagnose(
        image_bytes=img_bytes,
        description=description,
        context=context,
        crop=crop,
    )

    # 4. 安全校验
    validated = safety.check(answer, context)

    return QAResponse(**validated)


@router.post("/qa", response_model=QAResponse)
async def qa(
    description: str = Form(...),
    crop: str = Form(""),
    follow_up: str = Form(""),
) -> QAResponse:
    """纯文本农技问答（可追问）。"""
    rag = AgriRAG()
    prompt = PromptEngine()
    safety = SafetyChecker()

    context = rag.retrieve_text(description, crop=crop)
    answer = prompt.answer_question(
        question=description,
        crop=crop,
        context=context,
        follow_up=follow_up,
    )
    validated = safety.check(answer, context)

    return QAResponse(**validated)


@router.post("/feedback")
async def feedback(
    diagnosis_id: str = Form(...),
    rating: int = Form(...),  # 1-5
    comment: str = Form(""),
) -> dict:
    """用户反馈 → 偏好数据积累。"""
    return {"status": "received", "diagnosis_id": diagnosis_id}
