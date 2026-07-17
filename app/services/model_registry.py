"""ONNX 模型注册中心 — 单例管理所有模型的加载与访问"""

import logging
from pathlib import Path
from typing import Optional

import onnxruntime as ort

from app.config import get_settings, PROJECT_ROOT

logger = logging.getLogger(__name__)


class ModelInfo:
    """单个模型的信息"""
    def __init__(self, name: str, path: str, version: str, input_size: int, best_for: str,
                 input_format: str = "nchw"):
        self.name = name
        self.path = path
        self.version = version
        self.input_size = input_size
        self.best_for = best_for  # "portrait" | "landscape" | "both"
        self.input_format = input_format  # "nchw" | "nhwc"
        self.session: Optional[ort.InferenceSession] = None
        self.is_loaded = False

    def load(self) -> bool:
        """加载此模型的 ONNX session"""
        full_path = Path(self.path)
        if not full_path.exists():
            logger.warning(f"Model file not found, skipping: {full_path}")
            return False

        try:
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # CPU 线程配置
            sess_options.intra_op_num_threads = 4
            sess_options.inter_op_num_threads = 1

            self.session = ort.InferenceSession(
                str(full_path),
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )
            self.is_loaded = True
            logger.info(f"Model loaded: {self.name} (v{self.version}, {self.input_size}px) from {full_path}")
            return True
        except Exception as e:
            logger.error(f"Model load failed {self.name}: {e}")
            return False

    def unload(self):
        """释放模型内存"""
        self.session = None
        self.is_loaded = False


class ModelRegistry:
    """全局 ONNX 模型注册中心（单例）"""

    def __init__(self):
        self._models: dict[str, ModelInfo] = {}
        self._face_detector = None  # 延迟加载 MTCNN
        self._initialized = False

    def register_models(self):
        """注册所有可用的 AnimeGAN 模型（不加载）"""
        settings = get_settings()
        root = PROJECT_ROOT

        # === AnimeGANv2 风景模型 (256×256) ===
        self._models["hayao"] = ModelInfo(
            name="V2 宫崎骏 (Hayao)",
            path=str(root / settings.v2_hayao_path),
            version="v2",
            input_size=256,
            best_for="landscape",
        )
        self._models["shinkai"] = ModelInfo(
            name="V2 新海诚 (Shinkai)",
            path=str(root / settings.v2_shinkai_path),
            version="v2",
            input_size=256,
            best_for="landscape",
        )
        self._models["paprika"] = ModelInfo(
            name="V2 今敏 (Paprika)",
            path=str(root / settings.v2_paprika_path),
            version="v2",
            input_size=256,
            best_for="landscape",
        )

        # === AnimeGANv2 人像模型 (512×512) ===
        self._models["face_v2"] = ModelInfo(
            name="V2 人像模式",
            path=str(root / settings.v2_face_path),
            version="v2",
            input_size=512,
            best_for="portrait",
        )

        # === AnimeGANv3 高质量模型 (动态尺寸) ★ 推荐 ===
        self._models["v3_hayao"] = ModelInfo(
            name="⭐ 宫崎骏 v3 (Hayao)",
            path=str(root / settings.v3_hayao_path),
            version="v3",
            input_size=0,
            best_for="landscape",
            input_format="nhwc",
        )
        self._models["v3_shinkai"] = ModelInfo(
            name="⭐ 新海诚 v3 (Shinkai)",
            path=str(root / settings.v3_shinkai_path),
            version="v3",
            input_size=0,
            best_for="landscape",
            input_format="nhwc",
        )
        self._models["v3_jp_face"] = ModelInfo(
            name="⭐ 日漫人像 v3",
            path=str(root / settings.v3_jp_face_path),
            version="v3",
            input_size=0,
            best_for="portrait",
        )
        self._models["v3_portrait_sketch"] = ModelInfo(
            name="V3 人像素描",
            path=str(root / settings.v3_portrait_path),
            version="v3",
            input_size=0,
            best_for="portrait",
        )
        self._models["v3_paprika"] = ModelInfo(
            name="V3 今敏 (Paprika)",
            path=str(root / settings.v3_paprika_path),
            version="v3",
            input_size=0,
            best_for="landscape",
        )

    def load_all(self):
        """启动时加载所有存在的模型"""
        if self._initialized:
            return

        self.register_models()
        loaded_count = 0
        for key, model in self._models.items():
            if model.load():
                loaded_count += 1

        self._initialized = True
        logger.info(f"Model registry init complete: {loaded_count}/{len(self._models)} models loaded")

    def get_model(self, style: str) -> Optional[ModelInfo]:
        """获取指定风格的模型"""
        model = self._models.get(style)
        if model and model.is_loaded:
            return model
        return None

    def get_available_styles(self) -> list[ModelInfo]:
        """获取所有已加载的模型"""
        return [m for m in self._models.values() if m.is_loaded]

    def get_default_style(self) -> str:
        """获取默认风格（优先 v3 风景模型）"""
        for key in ["v3_hayao", "v3_shinkai", "v3_jp_face", "v3_portrait_sketch", "hayao", "face_v2"]:
            if key in self._models and self._models[key].is_loaded:
                return key
        for key, model in self._models.items():
            if model.is_loaded:
                return key
        return "v3_hayao"

    def get_best_model_for_face(self, has_face: bool) -> Optional[ModelInfo]:
        """根据是否有人脸选择最佳模型（优先 v3）"""
        if has_face:
            # 人像优先: v3 日漫人像 > v3 素描 > v2 人像
            for key in ["v3_jp_face", "v3_portrait_sketch", "face_v2"]:
                model = self._models.get(key)
                if model and model.is_loaded:
                    return model
        # 无人脸用风景模型: v3 Hayao > v3 Shinkai > v3 Paprika > v2
        for key in ["v3_hayao", "v3_shinkai", "v3_paprika", "hayao", "shinkai", "paprika"]:
            model = self._models.get(key)
            if model and model.is_loaded:
                return model
        return None

    @property
    def loaded_count(self) -> int:
        return sum(1 for m in self._models.values() if m.is_loaded)

    @property
    def total_count(self) -> int:
        return len(self._models)


# 全局单例
_registry: Optional[ModelRegistry] = None


def get_model_registry() -> ModelRegistry:
    """获取全局模型注册中心单例"""
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry
