"""异步任务管理器 — 管理表情包等长耗时任务的执行与状态查询"""

import logging
import threading
import time
import uuid
from typing import Any, Callable, Optional

from app.config import get_settings

logger = logging.getLogger(__name__)


class TaskManager:
    """内存级任务管理器（生产环境可替换为 arq + Redis）"""

    def __init__(self):
        self._tasks: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def create_task(self, task_type: str) -> str:
        """创建新任务，返回 task_id"""
        task_id = f"{task_type}_{uuid.uuid4().hex[:10]}"
        now = time.time()
        with self._lock:
            self._tasks[task_id] = {
                "task_id": task_id,
                "type": task_type,
                "status": "pending",
                "progress": None,
                "result": None,
                "error_message": None,
                "created_at": now,
                "updated_at": now,
            }
        return task_id

    def update_progress(self, task_id: str, current: int, total: int):
        """更新任务进度"""
        percent = round(current / max(total, 1) * 100, 1)
        with self._lock:
            if task_id in self._tasks:
                self._tasks[task_id]["status"] = "processing"
                self._tasks[task_id]["progress"] = {
                    "current": current,
                    "total": total,
                    "percent": percent,
                }
                self._tasks[task_id]["updated_at"] = time.time()

    def complete_task(self, task_id: str, result: dict[str, Any]):
        """标记任务完成"""
        with self._lock:
            if task_id in self._tasks:
                self._tasks[task_id]["status"] = "completed"
                self._tasks[task_id]["progress"] = {"current": 1, "total": 1, "percent": 100.0}
                self._tasks[task_id]["result"] = result
                self._tasks[task_id]["updated_at"] = time.time()

    def fail_task(self, task_id: str, error_message: str):
        """标记任务失败"""
        with self._lock:
            if task_id in self._tasks:
                self._tasks[task_id]["status"] = "failed"
                self._tasks[task_id]["error_message"] = error_message
                self._tasks[task_id]["updated_at"] = time.time()

    def get_task(self, task_id: str) -> Optional[dict[str, Any]]:
        """查询任务状态"""
        task = self._tasks.get(task_id)
        if task is None:
            return None

        # 检查过期
        settings = get_settings()
        age = time.time() - task["created_at"]
        if task["status"] in ("completed", "failed") and age > settings.task_result_ttl_seconds:
            with self._lock:
                self._tasks.pop(task_id, None)
            return None

        return dict(task)  # 返回副本

    def run_async(self, task_type: str, func: Callable, *args, **kwargs) -> str:
        """在后台线程中执行任务，返回 task_id"""
        task_id = self.create_task(task_type)

        def _run():
            try:
                self.update_progress(task_id, 0, 1)
                result = func(task_id=task_id, *args, **kwargs)
                self.complete_task(task_id, result)
            except Exception as e:
                logger.exception(f"任务 {task_id} 执行失败")
                self.fail_task(task_id, str(e))

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        return task_id

    def cleanup_expired(self):
        """清理过期任务"""
        settings = get_settings()
        now = time.time()
        with self._lock:
            expired = [
                tid for tid, t in self._tasks.items()
                if t["status"] in ("completed", "failed")
                and (now - t["created_at"]) > settings.task_result_ttl_seconds
            ]
            for tid in expired:
                del self._tasks[tid]
        if expired:
            logger.debug(f"清理 {len(expired)} 个过期任务")


# 全局单例
_task_manager: Optional[TaskManager] = None


def get_task_manager() -> TaskManager:
    global _task_manager
    if _task_manager is None:
        _task_manager = TaskManager()
    return _task_manager
