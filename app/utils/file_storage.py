"""文件存储管理 — 上传文件和生成结果的持久化"""

import uuid
from datetime import date
from pathlib import Path
from typing import Optional

import aiofiles
from PIL import Image

from app.config import get_settings


def _ensure_dir(path: Path) -> Path:
    """确保目录存在"""
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_output_dir() -> Path:
    """获取当天输出目录"""
    settings = get_settings()
    today = date.today().isoformat()
    output_dir = settings.resolve_path(settings.output_dir) / today
    return _ensure_dir(output_dir)


def get_upload_dir() -> Path:
    """获取上传目录"""
    settings = get_settings()
    upload_dir = settings.resolve_path(settings.upload_dir)
    return _ensure_dir(upload_dir)


def generate_filename(prefix: str, ext: str) -> str:
    """生成唯一文件名"""
    short_uuid = uuid.uuid4().hex[:12]
    return f"{prefix}_{short_uuid}.{ext}"


def save_image(image: Image.Image, prefix: str = "img", ext: str = "png") -> tuple[str, Path]:
    """保存 PIL Image 到输出目录，返回 (相对URL路径, 绝对路径)"""
    output_dir = get_output_dir()
    filename = generate_filename(prefix, ext)
    filepath = output_dir / filename
    image.save(filepath, format="PNG" if ext == "png" else ext.upper())

    today = date.today().isoformat()
    url = f"/static/output/{today}/{filename}"
    return url, filepath


async def save_upload_file(content: bytes, original_filename: str) -> tuple[str, Path]:
    """保存上传文件到 uploads 目录"""
    upload_dir = get_upload_dir()
    ext = Path(original_filename).suffix.lower().lstrip(".") or "png"
    filename = generate_filename("upload", ext)
    filepath = upload_dir / filename

    async with aiofiles.open(filepath, "wb") as f:
        await f.write(content)

    url = f"/static/uploads/{filename}"
    return url, filepath


def cleanup_file(filepath: Path) -> bool:
    """清理临时文件"""
    try:
        if filepath.exists():
            filepath.unlink()
            return True
    except OSError:
        pass
    return False


def get_file_size_kb(filepath: Path) -> float:
    """获取文件大小 (KB)"""
    return filepath.stat().st_size / 1024 if filepath.exists() else 0


def ensure_directories():
    """应用启动时确保所有必要目录存在"""
    settings = get_settings()
    dirs = [
        settings.resolve_path(settings.output_dir),
        settings.resolve_path(settings.upload_dir),
        settings.resolve_path("models/v2"),
        settings.resolve_path("models/v3"),
        settings.resolve_path("templates"),
        settings.resolve_path("fonts"),
        settings.resolve_path("data"),
    ]
    for d in dirs:
        _ensure_dir(d)
