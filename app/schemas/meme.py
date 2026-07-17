"""请求/响应 Pydantic 模型 — 表情包 & 文案"""

from pydantic import BaseModel, Field
from typing import Optional


class MemeTemplateTextSlot(BaseModel):
    """模板文字槽位定义"""
    key: str
    label: str
    max_length: int
    default: str
    editable: bool


class MemeTemplateImageSlot(BaseModel):
    """模板图片槽位定义"""
    label: str
    position: dict  # {x, y, width, height}
    shape: str = "rounded_rect"


class MemeTemplateInfo(BaseModel):
    """表情包模板信息"""
    id: str
    name: str
    category: str
    source: str  # "douyin_hot" | "classic" | "custom"
    thumbnail_url: str
    description: str
    text_slots: list[MemeTemplateTextSlot]
    image_slot: Optional[MemeTemplateImageSlot] = None
    hot_score: int = 0


class MemeTemplateListResponse(BaseModel):
    """模板列表响应"""
    templates: list[MemeTemplateInfo]
    total: int
    page: int
    page_size: int


class MemeGenerateResponse(BaseModel):
    """表情包生成响应"""
    task_id: str
    status: str  # "completed" | "processing"
    result: Optional[dict] = None  # { "image_url": "...", "template_used": "...", ... }


class CaptionGenerateRequest(BaseModel):
    """AI 文案生成请求"""
    prompt: str = Field(..., min_length=1, max_length=200, description="用户描述的心情/场景/主题")
    style: str = Field(default="funny", description="文案风格")
    count: int = Field(default=3, ge=1, le=5, description="返回备选文案数量")


class CaptionItem(BaseModel):
    """单条候选文案"""
    text: str
    style: str
    source: str = "ai_generated"
    length: int


class CaptionGenerateResponse(BaseModel):
    """AI 文案生成响应"""
    captions: list[CaptionItem]
    prompt_used: str
    generated_at: Optional[str] = None


class HotWordsRefreshResponse(BaseModel):
    """热梗刷新响应"""
    source: str
    fetched_at: str
    new_words_count: int
    top_words: list[dict]
