"""ONNX 模型下载脚本

从 HuggingFace / 国内镜像下载 AnimeGANv2 和 AnimeGANv3 预训练 ONNX 模型。

用法:
    python scripts/download_models.py              # 下载所有可用模型
    python scripts/download_models.py --v2         # 仅下载 v2 模型
    python scripts/download_models.py --v3         # 仅下载 v3 模型
    python scripts/download_models.py --list       # 列出所有模型及状态

手动下载（国内推荐）:
    蓝奏云: https://mrdou.lanzouw.com/b03xkwyra  密码: 52pj
    百度网盘: https://pan.baidu.com/s/1WDVBGmx4TEV8sefZSqx9Tw?pwd=52pj
    夸克: https://pan.quark.cn/s/2319f7452595

    下载 AnimeGANv3.zip 后解压到 models/v3/ 目录即可。
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ============================================================
# 模型配置
# ============================================================
MODELS = {
    # === AnimeGANv2 风景模型 (256×256 固定输入) ===
    "hayao": {
        "url": "https://huggingface.co/akhaliq/animeganv2-onnx/resolve/main/hayao.onnx",
        "path": "models/v2/hayao.onnx",
        "version": "v2",
        "size_mb": 8,
        "description": "宫崎骏 (Hayao) 风景 — 《起风了》画风，温暖治愈",
    },
    "shinkai": {
        "url": "https://huggingface.co/akhaliq/animeganv2-onnx/resolve/main/shinkai.onnx",
        "path": "models/v2/shinkai.onnx",
        "version": "v2",
        "size_mb": 8,
        "description": "新海诚 (Shinkai) 风景 — 《你的名字》画风，唯美清新",
    },
    "paprika": {
        "url": "https://huggingface.co/akhaliq/animeganv2-onnx/resolve/main/paprika.onnx",
        "path": "models/v2/paprika.onnx",
        "version": "v2",
        "size_mb": 8,
        "description": "今敏 (Paprika) 风景 — 《红辣椒》画风，绚丽奇幻",
    },

    # === AnimeGANv2 人像模型 (512×512 固定输入) ===
    "face_v2": {
        "url": "https://huggingface.co/akhaliq/animeganv2-onnx/resolve/main/face_paint_512_v2_0.onnx",
        "path": "models/v2/face_paint_512_v2_0.onnx",
        "version": "v2",
        "size_mb": 8,
        "description": "V2 人像动漫化 (512px, 面部细节优化)",
    },

    # === AnimeGANv3 高质量模型 (动态尺寸) ★ 推荐 ===
    "v3_hayao_36": {
        "url": "",  # 需手动下载（见上方说明）
        "path": "models/v3/AnimeGANv3_Hayao_36.onnx",
        "version": "v3",
        "size_mb": 4,
        "description": "⭐ 宫崎骏风格 v3 — 质量最好的通用动漫化模型",
    },
    "v3_shinkai_53": {
        "url": "",  # 需手动下载
        "path": "models/v3/Shinkai_53.onnx",
        "version": "v3",
        "size_mb": 4,
        "description": "⭐ 新海诚风格 v3 — 唯美光影质感",
    },
    "v3_jp_face": {
        "url": "",  # 需手动下载
        "path": "models/v3/AnimeGANv3_JP_face_v1.0.onnx",
        "version": "v3",
        "size_mb": 4,
        "description": "⭐ 日漫画风人像 — 最优人像动漫化质量",
    },
    "v3_portrait_sketch": {
        "url": "",  # 需手动下载
        "path": "models/v3/AnimeGANv3_PortraitSketch_25.onnx",
        "version": "v3",
        "size_mb": 4,
        "description": "人像素描风格 — 手绘线稿质感",
    },
    "v3_paprika_54": {
        "url": "",  # 需手动下载
        "path": "models/v3/Paprika_54.onnx",
        "version": "v3",
        "size_mb": 4,
        "description": "今敏风格 v3 — 绚丽奇幻色彩",
    },
}


def download_file(url: str, dest: Path) -> bool:
    """下载单个文件"""
    import urllib.request

    if dest.exists():
        size_mb = dest.stat().st_size / (1024 * 1024)
        logger.info(f"  已存在 ({size_mb:.1f} MB): {dest.name}")
        return True

    if not url:
        logger.info(f"  需手动下载 → {dest}")
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"  下载中: {url[:80]}...")

    try:
        urllib.request.urlretrieve(url, str(dest))
        size_mb = dest.stat().st_size / (1024 * 1024)
        logger.info(f"  下载完成 ({size_mb:.1f} MB): {dest.name}")
        return True
    except Exception as e:
        logger.error(f"  下载失败: {e}")
        if dest.exists():
            dest.unlink()
        return False


def check_models(project_root: Path):
    """列出所有模型状态"""
    logger.info(f"项目根目录: {project_root}")
    logger.info("=" * 60)
    for name, info in MODELS.items():
        dest = project_root / info["path"]
        status = "✅" if dest.exists() else "❌"
        size = f"({dest.stat().st_size / 1024 / 1024:.1f} MB)" if dest.exists() else ""
        logger.info(f"  {status} [{info['version'].upper()}] {info['description']} {size}")
        if not dest.exists():
            logger.info(f"       → {info['path']}")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="下载 AnimeGAN ONNX 模型")
    parser.add_argument("--v2", action="store_true", help="仅下载 v2 模型")
    parser.add_argument("--v3", action="store_true", help="仅下载 v3 模型")
    parser.add_argument("--list", action="store_true", help="列出所有模型及状态")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent

    if args.list:
        check_models(project_root)
        return 0

    logger.info(f"项目根目录: {project_root}")
    logger.info("=" * 60)

    # 收集要下载的模型
    success = 0
    total = 0
    manual = 0

    for name, info in MODELS.items():
        if args.v2 and info["version"] != "v2":
            continue
        if args.v3 and info["version"] != "v3":
            continue

        total += 1
        logger.info(f"[{info['version'].upper()}] {info['description']}")
        dest = project_root / info["path"]

        if not info["url"]:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                size_mb = dest.stat().st_size / (1024 * 1024)
                logger.info(f"  已存在 ({size_mb:.1f} MB): {dest.name}")
                success += 1
            else:
                logger.info(f"  需手动下载 → {info['path']}")
                manual += 1
        elif download_file(info["url"], dest):
            success += 1

    logger.info("=" * 60)
    logger.info(f"自动下载: {success - (total - manual - success)} 个成功")
    logger.info(f"已存在: {success} 个可用")
    logger.info(f"需手动下载: {manual} 个")

    if manual > 0:
        logger.info("")
        logger.info("📦 v3 模型手动下载:")
        logger.info("   蓝奏云: https://mrdou.lanzouw.com/b03xkwyra  密码: 52pj")
        logger.info("   下载 AnimeGANv3.zip → 解压到 models/v3/")
        logger.info("   需要的文件:")
        for name, info in MODELS.items():
            dest = project_root / info["path"]
            if not info["url"] and not dest.exists():
                logger.info(f"     - {info['path']}")

    return 0 if success > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
