"""API 路由 — 通用任务状态查询"""

from fastapi import APIRouter, HTTPException

from app.schemas.common import ApiResponse
from app.schemas.task import TaskResponse
from app.services.task_manager import get_task_manager

router = APIRouter(prefix="/api/v1/task", tags=["Task 任务"])


@router.get("/{task_id}", response_model=ApiResponse[TaskResponse])
async def get_task_status(task_id: str):
    """查询异步任务状态"""
    task_manager = get_task_manager()
    task = task_manager.get_task(task_id)

    if task is None:
        raise HTTPException(status_code=404, detail=f"任务不存在或已过期: {task_id}")

    return ApiResponse.ok(TaskResponse(
        task_id=task["task_id"],
        type=task["type"],
        status=task["status"],
        progress=task.get("progress"),
        result=task.get("result"),
        error_message=task.get("error_message"),
        created_at=None,  # 后续可用 isoformat
    ))
