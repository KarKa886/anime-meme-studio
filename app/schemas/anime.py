"""请求/响应 Pydantic 模型 — 单图动漫化"""

from pydantic import BaseModel, Field


class AnimePhotoResponse(BaseModel):
    """单图动漫化成功响应"""
    image_url: str
    style_used: str
    model_version: str
    has_face: bool
    width: int
    height: int
    processing_time_ms: float


class StyleInfo(BaseModel):
    """动漫风格信息"""
    id: str
    name: str
    model_version: str
    description: str
    best_for: str  # "portrait" | "landscape" | "both"


class StyleListResponse(BaseModel):
    """可用风格列表"""
    styles: list[StyleInfo]
    default: str
