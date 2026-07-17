"""应用配置管理 — 从环境变量 / .env 文件加载"""

import os
from pathlib import Path
from pydantic_settings import BaseSettings
from functools import lru_cache

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # ====== App ======
    app_name: str = "AnimeMemeStudio"
    app_version: str = "1.0.0"
    debug: bool = True
    secret_key: str = "change-me-in-production"

    # ====== Server ======
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1

    # ====== CORS ======
    cors_origins: str = "http://localhost:3000,http://localhost:5173"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    # ====== Model Paths ======
    models_dir: str = "models"
    v2_hayao_path: str = "models/v2/hayao.onnx"
    v2_shinkai_path: str = "models/v2/shinkai.onnx"
    v2_paprika_path: str = "models/v2/paprika.onnx"
    v2_face_path: str = "models/v2/face_paint_512_v2_0.onnx"
    # AnimeGANv3 高质量模型
    v3_hayao_path: str = "models/v3/AnimeGANv3_Hayao_36.onnx"
    v3_shinkai_path: str = "models/v3/AnimeGANv3_Shinkai_37.onnx"
    v3_jp_face_path: str = "models/v3/AnimeGANv3_JP_face_v1.0.onnx"
    v3_portrait_path: str = "models/v3/AnimeGANv3_PortraitSketch_25.onnx"
    v3_paprika_path: str = "models/v3/Paprika_54.onnx"

    # ====== Rate Limiting ======
    rate_limit_photo: str = "20/minute"

    rate_limit_meme: str = "15/minute"
    rate_limit_caption: str = "30/minute"

    # ====== LLM API ======
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    llm_provider: str = "deepseek"  # "deepseek" | "none"
    llm_model: str = "deepseek-chat"

    # ====== AI 图片增强 (云端动漫化) ======
    anime_cloud_provider: str = "modelscope"  # "modelscope" | "siliconflow" | "none"
    anime_cloud_api_key: str = ""  # 魔搭 ms-xxx 或 硅基流动 sk-xxx

    # ====== File Storage ======
    max_upload_size_mb: int = 30
    static_dir: str = "static"
    output_dir: str = "static/output"
    upload_dir: str = "static/uploads"

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    # ====== Task Queue ======
    task_result_ttl_seconds: int = 3600


    # ====== Path Helpers ======
    def resolve_path(self, relative_path: str) -> Path:
        """将相对路径转为绝对路径（相对于项目根目录）"""
        return PROJECT_ROOT / relative_path

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }


@lru_cache()
def get_settings() -> Settings:
    return Settings()
