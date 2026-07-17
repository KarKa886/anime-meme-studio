"""云端 AI 动漫化服务

支持平台（国内可访问）:
  - 魔搭 ModelScope  : api-inference.modelscope.cn  免费 2000次/天
  - 硅基流动 SiliconFlow: api.siliconflow.cn        OpenAI兼容

双模式策略:
  云端优先 → 失败降级 AnimeGANv3 本地 ONNX
"""

from __future__ import annotations

import base64
import io
import logging
import time
from typing import Optional

import httpx
from PIL import Image

from app.config import get_settings

logger = logging.getLogger(__name__)

# 可用的动漫化模型（按平台）
MODELS = {
    "modelscope": {
        "base_url": "https://api-inference.modelscope.cn/v1",
        "model": "iic/photo2cartoon",  # 魔搭照片转动漫
    },
    "siliconflow": {
        "base_url": "https://api.siliconflow.cn/v1",
        "model": "Qwen/Qwen-Image",  # 支持多风格包括 anime
    },
}


class AnimeDiffusionService:
    """云端 AI 动漫化（魔搭 / 硅基流动）"""

    def __init__(self):
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(60.0))
        return self._client

    async def infer(
        self,
        image: Image.Image,
        prompt: str = "",
    ) -> dict:
        """调用云端 API 进行 img2img 动漫化

        Args:
            image: 输入照片 (PIL Image RGB)
            prompt: 提示词（留空则用默认动漫风格提示词）

        Returns:
            {"image": PIL Image, "model": str, "elapsed_ms": float, "source": str}
        """
        settings = get_settings()
        provider = settings.anime_cloud_provider  # "modelscope" | "siliconflow"
        api_key = settings.anime_cloud_api_key

        if provider not in MODELS:
            raise RuntimeError(f"未知平台: {provider}，可选: {list(MODELS.keys())}")
        if not api_key:
            raise RuntimeError(f"未配置 ANIME_CLOUD_API_KEY，请在 .env 中设置 {provider} 的 API Key")

        cfg = MODELS[provider]

        t0 = time.time()

        # 压缩图片（云端 API 通常限制文件大小）
        w, h = image.size
        max_side = max(w, h)
        if max_side > 1024:
            ratio = 1024 / max_side
            image = image.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        img_b64 = base64.b64encode(buf.getvalue()).decode()

        # 默认提示词
        if not prompt:
            prompt = (
                "anime style, studio ghibli, clean lines, cel shaded, "
                "vibrant colors, high quality, masterpiece"
            )

        client = await self._get_client()

        # ---- 魔搭 API ----
        if provider == "modelscope":
            resp = await client.post(
                f"{cfg['base_url']}/images/generations",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": cfg["model"],
                    "prompt": prompt,
                    "image": img_b64,  # 输入图片 base64
                    "n": 1,
                    "size": "1024x1024",
                },
            )

        # ---- 硅基流动 API (OpenAI 兼容) ----
        elif provider == "siliconflow":
            resp = await client.post(
                f"{cfg['base_url']}/images/generations",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": cfg["model"],
                    "prompt": prompt,
                    "image": img_b64,
                    "n": 1,
                },
            )

        if resp.status_code == 503:
            raise RuntimeError("云端模型正在加载中，请稍后重试")
        elif resp.status_code != 200:
            raise RuntimeError(
                f"{provider} API error ({resp.status_code}): {resp.text[:400]}"
            )

        data = resp.json()

        # 解析返回的图片
        try:
            if "data" in data and len(data["data"]) > 0:
                img_url = data["data"][0].get("url") or data["data"][0].get("b64_json")
                if img_url:
                    if img_url.startswith("http"):
                        img_resp = await client.get(img_url)
                        result = Image.open(io.BytesIO(img_resp.content)).convert("RGB")
                    else:
                        img_bytes = base64.b64decode(img_url)
                        result = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                else:
                    raise RuntimeError(f"响应格式异常: {data}")
            else:
                raise RuntimeError(f"响应中无图片数据: {data}")
        except RuntimeError:
            raise
        except Exception as e:
            raise RuntimeError(f"解析响应失败: {e}\n原始: {str(data)[:300]}")

        elapsed = (time.time() - t0) * 1000
        logger.info(f"{provider} anime: {elapsed:.0f}ms, {result.size[0]}x{result.size[1]}")

        return {
            "image": result,
            "model": cfg["model"],
            "elapsed_ms": elapsed,
            "source": provider,
        }

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None


# 全局单例
_diffusion_service: Optional[AnimeDiffusionService] = None


def get_diffusion_service() -> AnimeDiffusionService:
    global _diffusion_service
    if _diffusion_service is None:
        _diffusion_service = AnimeDiffusionService()
    return _diffusion_service
