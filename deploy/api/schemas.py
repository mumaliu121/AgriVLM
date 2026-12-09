"""AgriVLM API 请求/响应模型"""

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., description="服务状态")
    version: str = Field(..., description="版本")
    model: dict[str, Any] | None = Field(default=None, description="推理后端信息")


class DiagnosisResult(BaseModel):
    diagnosis: str = Field(..., description="病害/虫害诊断")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="置信度 0-1")
    evidence: list[str] = Field(default_factory=list, description="引用依据 doc_id#chunk")
    treatment: list[str] = Field(default_factory=list, description="防治建议")
    safety: dict[str, Any] = Field(
        default_factory=dict,
        description="用药安全信息（农药名、剂量、安全间隔期）",
    )
    follow_up: list[str] = Field(
        default_factory=list,
        description="需要追问的问题",
    )
    risk_level: str = Field(default="medium", description="风险等级: low|medium|high")
    grounding_status: str = Field(
        default="unknown",
        description="是否有依据: grounded|ungrounded|no_pesticide|unknown",
    )
    latency_ms: float | None = Field(default=None, description="服务端耗时（毫秒）")
    corrected: bool = Field(default=False, description="是否经 Stage 1 图像分类后处理纠偏（健康→病害改判）")
