"""请求/响应 Pydantic 模型 — 任务管理"""

from pydantic import BaseModel
from typing import Any, Optional


class TaskProgress(BaseModel):
    """任务进度"""
    current: int
    total: int
    percent: float


class TaskResponse(BaseModel):
    """通用任务状态查询响应"""
    task_id: str
    type: str  # "photo" | "meme"
    status: str  # "pending" | "processing" | "completed" | "failed"
    progress: Optional[TaskProgress] = None
    result: Optional[dict[str, Any]] = None
    error_message: Optional[str] = None
    created_at: Optional[str] = None
