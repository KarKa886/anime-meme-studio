# AnimeMemeStudio — Docker 镜像
# 构建: docker build -t anime-meme-studio .
# 运行: docker run -p 8000:8000 anime-meme-studio

FROM python:3.11-slim

LABEL org.opencontainers.image.title="AnimeMemeStudio"
LABEL org.opencontainers.image.description="动漫化表情包生成站 — 基于 AnimeGANv2/v3 ONNX"

# 环境变量
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# ---- 系统依赖 ----
# ffmpeg 预留（后续功能可能需要）
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ---- Python 依赖 ----
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---- 字体（CJK 支持） ----
RUN apt-get update && apt-get install -y --no-install-recommends \
    fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

# ---- 应用代码 ----
COPY . .

# ---- 创建目录 ----
RUN mkdir -p static/output static/uploads models/v2 models/v3

# ---- 下载 ONNX 模型 ----
# 仅在构建时下载（可选，也可以运行时挂载 volume）
RUN python scripts/download_models.py || echo "Model download skipped (will check at runtime)"

# ---- 启动 ----
EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
