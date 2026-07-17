"""通用 API 响应包装"""

from typing import Any, Generic, Optional, TypeVar
from pydantic import BaseModel

T = TypeVar("T")


class ApiResponse(BaseModel, Generic[T]):
    """统一的 API 响应格式"""
    code: int = 0
    message: str = "success"
    data: Optional[T] = None
    request_id: Optional[str] = None

    @classmethod
    def ok(cls, data: T, message: str = "success") -> "ApiResponse[T]":
        return cls(code=0, message=message, data=data)

    @classmethod
    def error(cls, code: int, message: str) -> "ApiResponse":
        return cls(code=code, message=message, data=None)


class ErrorResponse(BaseModel):
    """错误详情"""
    code: int
    message: str
    detail: Optional[str] = None
