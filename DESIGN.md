# 🎨 动漫化表情包与 GIF 生成站 — 系统设计文档 (v2)

> 基于 TachibanaYoshino/AnimeGANv2 + AnimeGANv3 真实项目架构

---

## 〇、模型选型与来源

### 0.1 模型矩阵

| 版本 | 仓库 | 框架 | ONNX 来源 | 模型大小 | 适用场景 |
|------|------|------|-----------|---------|---------|
| **AnimeGANv2** | [TachibanaYoshino/AnimeGANv2](https://github.com/TachibanaYoshino/AnimeGANv2) | TensorFlow → ONNX | `pb_and_onnx_model/` 目录直接导出 | ~8 MB (generator) | **风景照**、全身照 |
| **AnimeGANv2 (PyTorch)** | [bryandlee/animegan2-pytorch](https://github.com/bryandlee/animegan2-pytorch) | PyTorch → ONNX | torch.hub 加载后 export | ~8 MB | 同上，社区维护更活跃 |
| **AnimeGANv2 Face** | 同上 | PyTorch | `face_paint_512_v2_0.onnx` | ~8 MB | **人像特写** (512×512) |
| **AnimeGANv3** | [TachibanaYoshino/AnimeGANv3](https://github.com/TachibanaYoshino/AnimeGANv3) | TF → ONNX | `deploy/` 目录预置 ONNX | 4~251 MB | **全图推理**，风格更多 |
| **AnimeGANv3 Portrait** | [AnimeGANv3_Portrait_Inference](https://github.com/TachibanaYoshino/AnimeGANv3_Portrait_Inference) | ONNX 原生 | HuggingFace: `public-data/AnimeGANv3-portrait-sketch` | ~4.2 MB | **人像 + 背景分离** |

### 0.2 风格支持

**AnimeGANv2 (3 种经典风格):**
- 🏔️ **Hayao (宫崎骏)** — 《起风了》画风
- 🌸 **Shinkai (新海诚)** — 《你的名字》《天气之子》画风
- 🎬 **Paprika (今敏)** — 《红辣椒》画风

**AnimeGANv3 (风格更多更现代):**
- Kpop、USA、Disney、Arcane (英雄联盟)、Nordic Myth、Portrait Sketch、Comic 等

### 0.3 我们的选型策略

```
用户上传图片
    │
    ├── 检测到人脸（MTCNN）──► AnimeGANv3 Portrait (HuggingFace ONNX)
    │                         风格：Portrait Sketch / Kpop / Disney
    │
    └── 无人脸（风景/物体）──► AnimeGANv2 (bryandlee PyTorch → ONNX)
                              风格：Hayao / Shinkai / Paprika
```

> **为什么混合使用？** v3 Portrait 的人像效果最好（皮肤处理自然、五官保留好），但 v2 的风景风格最经典成熟。两者 ONNX 都已公开可用，无需自己训练或导出。

---

## 一、系统架构设计

### 1.1 整体架构

```
┌──────────────────────────────────────────────────────────────────┐
│                    Frontend (React / Vue)                         │
│  上传 → 风格选择 → 预览 → AI文案 → 模板选择 → 生成 → 下载/分享    │
└──────────────────────────────┬───────────────────────────────────┘
                               │ HTTP REST + multipart/form-data
                               ▼
┌──────────────────────────────────────────────────────────────────┐
│              FastAPI Gateway (公网部署)                            │
│                                                                   │
│  /api/v1/anime/photo        (单图动漫化)                           │
│  /api/v1/anime/gif           (GIF 动漫化，异步)                     │
│  /api/v1/meme/generate       (表情包生成)                           │
│  /api/v1/meme/templates      (模板列表)                            │
│  /api/v1/meme/caption/generate  (🆕 AI 文案生成)                    │
│  /api/v1/task/{id}           (任务状态查询)                         │
│                                                                   │
│  中间件: CORS │ Rate Limit │ Request ID │ Error Handler           │
└──────┬──────────────┬──────────────────┬─────────────────────────┘
       │              │                  │
       ▼              ▼                  ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────────────────────┐
│ AnimeGAN     │ │ GIF Pipeline │ │ Meme Pipeline                │
│ Inference    │ │              │ │                              │
│              │ │ ffmpeg拆帧   │ │ 1. AnimeGAN 动漫化            │
│ v2 Hayao     │ │ → 逐帧推理   │ │ 2. 🆕 AI Caption 生成文案     │
│ v2 Shinkai   │ │ → ffmpeg重组 │ │ 3. 模板引擎 布局              │
│ v2 Paprika   │ │              │ │ 4. Pillow 文字描边合成        │
│ v3 Portrait  │ │ 内存池管理   │ │ 5. 输出表情包                 │
│ v3 Kpop/其他 │ │ 帧采样降负载 │ │                              │
└──────┬───────┘ └──────┬───────┘ └────────────┬─────────────────┘
       │                │                      │
       └────────────────┼──────────────────────┘
                        │
               ┌────────▼────────┐   ┌──────────────────┐
               │   Task Queue    │   │  🆕 LLM API      │
               │ (BackgroundTasks│   │  (Claude / GPT)  │
               │  / arq+Redis)   │   │  文案智能生成     │
               └────────┬────────┘   └──────────────────┘
                        │
               ┌────────▼────────┐
               │  File Storage   │
               │ (本地 static/   │
               │  或 MinIO/OSS)  │
               └─────────────────┘
```

### 1.2 模型加载策略（核心设计）

参考 AnimeGANv2/v3 的实际推理代码，模型在服务启动时**单例预加载**：

```python
# 伪代码：服务启动时的模型初始化
class ModelRegistry:
    """管理所有 ONNX 模型的单例加载"""

    def __init__(self):
        self.models = {}

    def load_all(self):
        # AnimeGANv2 风景模型 (256×256 输入)
        self.models["v2_hayao"] = ort.InferenceSession("models/v2/hayao.onnx")
        self.models["v2_shinkai"] = ort.InferenceSession("models/v2/shinkai.onnx")
        self.models["v2_paprika"] = ort.InferenceSession("models/v2/paprika.onnx")

        # AnimeGANv2 人像模型 (512×512 输入)
        self.models["v2_face"] = ort.InferenceSession("models/v2/face_paint_512_v2_0.onnx")

        # AnimeGANv3 Portrait (HuggingFace 下载)
        self.models["v3_portrait"] = ort.InferenceSession(
            "models/v3/AnimeGANv3_PortraitSketch_25.onnx"
        )

        # 人脸检测器 (MTCNN，用于 v3)
        self.face_detector = MTCNN(image_size=256, margin=80)

# 全局单例
registry = ModelRegistry()

@app.on_event("startup")
async def startup():
    registry.load_all()  # 启动时一次性加载，后续请求直接复用
```

**关键点：**
- 每个 ONNX session 只加载一次，请求间共享内存
- v2 和 v3 的预处理/后处理**数值范围不同**，需分开实现（见下文）
- MTCNN 人脸检测也是单例，避免每次请求重复加载

---

## 二、API 契约定义

### 2.1 单图动漫化

```
POST /api/v1/anime/photo
Content-Type: multipart/form-data
```

**Request:**
| 字段 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `image` | File | ✅ | — | jpg/png/webp，最大 10MB |
| `style` | str | ❌ | `"hayao"` | `hayao` / `shinkai` / `paprika` / `portrait_sketch` / `kpop` / `disney` / `arcane` |
| `auto_face` | bool | ❌ | `true` | 是否自动检测人脸并选用最佳模型 |

**Response (200):**
```json
{
  "code": 0,
  "message": "success",
  "data": {
    "image_url": "/static/output/img_abc123.png",
    "style_used": "portrait_sketch",
    "model_version": "v3",
    "has_face": true,
    "width": 800,
    "height": 600,
    "processing_time_ms": 850
  }
}
```

### 2.2 GIF 动漫化（异步）

```
POST /api/v1/anime/gif
Content-Type: multipart/form-data
```

**Request:**
| 字段 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `gif` | File | ✅ | — | GIF，最大 30MB |
| `style` | str | ❌ | `"hayao"` | 同单图 |
| `max_frames` | int | ❌ | `30` | 最大处理帧数，上限 60 |
| `frame_skip` | int | ❌ | `2` | 帧采样间隔：1=每帧处理，2=隔1取1，3=隔2取1 |
| `quality` | str | ❌ | `"medium"` | `high` / `medium` / `low` |

**Response (202 Accepted):**
```json
{
  "code": 0,
  "message": "任务已创建",
  "data": {
    "task_id": "gif_xyz789",
    "estimated_seconds": 35,
    "status_url": "/api/v1/task/gif_xyz789"
  }
}
```

### 2.3 任务状态查询

```
GET /api/v1/task/{task_id}
```

**Response (处理中):**
```json
{
  "code": 0,
  "data": {
    "task_id": "gif_xyz789",
    "type": "gif",
    "status": "processing",
    "progress": { "current": 12, "total": 30, "percent": 40.0 },
    "result": null
  }
}
```

**Response (完成):**
```json
{
  "code": 0,
  "data": {
    "task_id": "gif_xyz789",
    "status": "completed",
    "result": {
      "gif_url": "/static/output/gif_xyz789.gif",
      "file_size_kb": 1840,
      "frame_count": 30,
      "processing_time_ms": 28500
    }
  }
}
```

### 2.4 表情包模板列表

```
GET /api/v1/meme/templates?category=trending&page=1&page_size=20
```

### 2.5 表情包生成

```
POST /api/v1/meme/generate
Content-Type: multipart/form-data
```

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `image` | File | ✅ | 用户照片 |
| `template_id` | str | ✅ | 模板 ID |
| `custom_texts` | str | ❌ | JSON: `{"main_text": "自定义文案"}` |
| `style` | str | ❌ | 动漫风格，默认自动检测 |
| `return_type` | str | ❌ | `url` / `base64` |

### 2.6 🆕 AI 文案生成

```
POST /api/v1/meme/caption/generate
Content-Type: application/json
```

**Request:**
```json
{
  "prompt": "我是一个苦命的打工人，今天周五了",
  "style": "funny",
  "count": 3
}
```

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `prompt` | str | ✅ | — | 用户描述的心情/场景/主题 |
| `style` | str | ❌ | `"funny"` | `funny`(沙雕) / `sarcastic`(阴阳怪气) / `cute`(可爱) / `motivational`(励志) / `romantic`(深情) |
| `count` | int | ❌ | `3` | 返回备选文案数量 (1~5) |

**Response (200):**
```json
{
  "code": 0,
  "data": {
    "captions": [
      {
        "text": "打工人打工魂，打工都是人上人 💪",
        "style": "funny",
        "source": "ai_generated",
        "length": 18
      },
      {
        "text": "周五了，摸鱼的DNA动了！谁也别拦我",
        "style": "funny",
        "source": "ai_generated",
        "length": 20
      },
      {
        "text": "别人的周五是狂欢，我的周五是假装很忙",
        "style": "funny",
        "source": "ai_generated",
        "length": 21
      }
    ],
    "prompt_used": "我是一个苦命的打工人，今天周五了",
    "generated_at": "2026-07-16T12:00:00Z"
  }
}
```

### 2.7 🆕 前端公网接口汇总

#### 健康检查
```
GET /api/v1/health
→ { "status": "ok", "version": "1.0.0", "models_loaded": 4, "uptime_seconds": 3600 }
```

#### 获取可用风格列表（前端下拉框用）
```
GET /api/v1/anime/styles
→ { "styles": [...], "default": "hayao" }
```

---

## 三、核心模块技术方案

### 3.0 🆕 AI 文案生成器（Caption Generator）

#### 设计理念

用户上传照片并动漫化后，最关键的社交传播环节就是**配什么文案**。与其让用户自己翻梗词库，不如让 AI 根据用户的一句话描述，直接生成多条符合抖音风格的爆款文案。

#### 数据流

```
用户输入 prompt ──► LLM API ──► 返回 N 条候选文案 ──► 用户选择/编辑
  "今天好累"          │                                    │
                      ▼                                    ▼
              System Prompt:                    前端展示 3 条文案供选择
              "你是一个抖音爆款文案生成器，          │
               擅长创作沙雕、搞笑、有网感的          ▼
               短文案（15-30字）..."          选中的文案 → 送入 Meme Pipeline
                                                         → Pillow 描边渲染
```

#### LLM 后端选型

| 方案 | 模型 | 成本 | 中文创意能力 | 延迟 |
|------|------|------|-------------|------|
| **首选** | Claude API (Haiku 4.5) | ~$0.001/次 | ⭐⭐⭐⭐⭐ | <1s |
| 备选 | OpenAI GPT-4o-mini | ~$0.001/次 | ⭐⭐⭐⭐ | <1s |
| 离线兜底 | 模板匹配（关键词→预置文案） | 🆓 | ⭐⭐ | 0ms |

**推荐 Claude Haiku 4.5**：中文网感最好，成本极低（$0.001/次意味着 $1 = 1000 次生成），而且天然支持流式输出（可以给前端打字机效果）。

#### System Prompt 设计（核心）

```
你是一个抖音爆款表情包文案生成器。

用户会告诉你 ta 现在的心情或想表达的内容。
请你生成 {count} 条适合做成表情包的短文案。

规则：
1. 每条 8-25 个字，太长图片放不下
2. 风格必须是"{style_desc}"，要有网感、像真人发的
3. 可以用 emoji（但不要超过 1 个/条）
4. 如果涉及谐音梗、流行语，优先使用
5. 不要加引号、不要编号，纯文案

输出格式：每行一条文案，不要有其他文字。
```

#### 降级策略（LLM 不可用时的兜底）

```python
# 内置模板匹配：关键词 → 预置文案
FALLBACK_PATTERNS = {
    "累": ["我太难了 😫", "累到变形", "灵魂出窍中..."],
    "开心": ["今天也是元气满满的一天 ✨", "笑死我对你有什么好处"],
    "穷": ["贫穷限制了我的想象力", "月薪三千，气质拿捏"],
    "周五": ["周五不蹦迪，周末变垃圾", "摸到就是赚到"],
    # ... 更多预置模板
}
```

---

### 3.4 🆕 公网部署与前端接口设计

#### 中间件栈

```
请求到达
  │
  ▼
┌──────────────┐
│  CORS        │  ← 允许前端域名跨域访问
└──────────────┘
  │
  ▼
┌──────────────┐
│  Rate Limit  │  ← IP 级别限流（slowapi + Redis）
└──────────────┘
  │
  ▼
┌──────────────┐
│  Request ID  │  ← 每个请求注入 X-Request-ID
└──────────────┘
  │
  ▼
┌──────────────┐
│  Validate    │  ← 文件大小/类型校验
└──────────────┘
  │
  ▼
  路由处理
  │
  ▼
┌──────────────┐
│  Error       │  ← 统一异常 → 标准 JSON 错误响应
└──────────────┘
```

#### CORS 配置

```python
# 开发环境
ALLOWED_ORIGINS = [
    "http://localhost:3000",   # React dev server
    "http://localhost:5173",   # Vite dev server
]
# 生产环境 → 从环境变量读取实际域名
```

#### 限流策略

| 端点 | 限制 | 说明 |
|------|------|------|
| `/anime/photo` | 20 次/分钟/IP | 推理计算密集 |
| `/anime/gif` | 5 次/分钟/IP | 异步但更耗资源 |
| `/meme/caption/generate` | 30 次/分钟/IP | LLM API 有成本 |
| `/meme/generate` | 15 次/分钟/IP | 合成中等开销 |
| 其他 GET | 60 次/分钟/IP | 模板/状态查询 |

#### 统一响应格式

```json
// 成功
{ "code": 0, "message": "success", "data": {...} }

// 业务错误
{ "code": 40001, "message": "图片格式不支持，仅接受 jpg/png/webp", "data": null }

// 系统错误
{ "code": 50000, "message": "服务器内部错误", "data": null, "request_id": "req_abc123" }
```

#### 错误码规范

| 范围 | 含义 |
|------|------|
| `0` | 成功 |
| `40001-40099` | 请求参数/文件不合法 |
| `40100-40199` | 频率限制 |
| `40400-40499` | 资源不存在（task、template 等） |
| `50000-50099` | 服务内部错误（模型推理失败、LLM 超时等） |

#### 文件上传安全

```python
# 前端分片上传支持（大 GIF）
POST /api/v1/upload/init      # 初始化上传会话
POST /api/v1/upload/{id}/chunk # 上传分片
POST /api/v1/upload/{id}/complete # 合并分片

# 防止恶意上传
MAX_FILE_SIZE = 30 * 1024 * 1024  # 30MB
ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp", "image/gif"]
# 额外：用 python-magic 检查真实 MIME，防止改扩展名绕过
```

#### 静态资源 CDN 友好

```python
# 输出文件命名：/{output_type}/{date}/{uuid}.{ext}
# 例如：/static/output/2026-07-16/abc123def.png
# 优点：可按日期做 CDN 缓存策略、方便清理过期文件
```

#### 前端 SDK 友好设计

每个响应包含前端可直接使用的字段，无需额外计算：

```json
// 任务进度 → 前端进度条
{ "progress": { "current": 12, "total": 30, "percent": 40.0 } }

// 文案候选 → 前端直接渲染选择器
{ "captions": [{ "text": "...", "style": "funny" }] }

// 风格列表 → 前端下拉框
{ "styles": [{ "id": "hayao", "name": "宫崎骏", "preview_url": "..." }] }
```

---

## 四、项目目录结构

### 3.1 AnimeGAN 推理服务

#### 预处理流程（参考官方实现）

**AnimeGANv2 (风景模型，256×256):**
```python
def preprocess_v2(image: Image.Image) -> np.ndarray:
    img = image.resize((256, 256), Image.BICUBIC)
    arr = np.array(img).astype(np.float32)
    arr = arr / 127.5 - 1.0          # 归一化到 [-1, 1]
    arr = np.transpose(arr, (2, 0, 1))  # HWC → CHW
    arr = np.expand_dims(arr, axis=0)   # (1, 3, 256, 256)
    return arr
```

**AnimeGANv2 (人像模型，512×512):**
```python
def preprocess_v2_face(image: Image.Image) -> np.ndarray:
    img = image.resize((512, 512), Image.BICUBIC)
    arr = np.array(img).astype(np.float32)
    arr = arr[:, :, ::-1].copy()      # RGB → BGR (OpenCV convention)
    arr = arr.transpose(2, 0, 1)       # HWC → CHW
    arr = arr * 2 - 1                  # 缩放到 [-1, 1]
    arr = arr.reshape(-1, 3, 512, 512)
    return arr
```

**AnimeGANv3 (动态尺寸，取 32 的倍数):**
```python
def preprocess_v3(image: Image.Image) -> np.ndarray:
    # v3 要求输入尺寸为 32 的倍数
    w, h = image.size
    new_w = (w // 32) * 32
    new_h = (h // 32) * 32
    img = image.resize((new_w, new_h), Image.BICUBIC)

    arr = np.array(img).astype(np.float32)
    arr = arr[:, :, ::-1].copy()       # RGB → BGR
    arr = arr / 127.5 - 1.0             # 归一化到 [-1, 1]
    arr = np.transpose(arr, (2, 0, 1))  # HWC → CHW
    arr = np.expand_dims(arr, axis=0)   # (1, 3, H, W)
    return arr
```

#### 后处理（所有模型通用）

```python
def postprocess(output: np.ndarray) -> Image.Image:
    arr = np.squeeze(output)              # 去掉 batch 维度
    arr = np.transpose(arr, (1, 2, 0))    # CHW → HWC
    arr = ((arr + 1.0) * 127.5)           # [-1,1] → [0,255]
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    arr = arr[:, :, ::-1]                 # BGR → RGB
    return Image.fromarray(arr)
```

#### 性能基准（i5-1135G7 参考）

| 方法 | 推理时间 | 内存 | 备注 |
|------|---------|------|------|
| ONNX CPU | 1.4 s | ~980 MB | 基准 |
| ONNX + INT8 量化 | **0.9 s** | ~760 MB | 推荐 CPU 方案 |
| ONNX + GPU (CUDA) | 0.3 s | ~2.1 GB | 需 NVIDIA GPU |

> **对 GIF 的影响**：单帧 0.9s × 30 帧 = **27 秒**，对用户可接受（异步等待）。

---

### 3.2 GIF 处理管线

```
GIF 上传 → 临时目录 → ffmpeg 拆帧 → PNG 序列
                                           │
                         ┌─────────────────┘
                         ▼
                  ┌──────────────┐
                  │  帧采样策略    │
                  │  隔1取1 = 全量 │
                  │  隔2取1 = 50% │
                  │  隔3取1 = 33% │
                  └──────────────┘
                         │
                         ▼
                  ┌──────────────┐
                  │  逐帧推理      │
                  │  复用 AnimeGAN │
                  │  .infer(frame) │
                  └──────────────┘
                         │
                         ▼
                  ┌──────────────┐
                  │  ffmpeg 重组  │
                  │  palettegen   │
                  │  paletteuse   │
                  └──────────────┘
                         │
                         ▼
                    输出动漫 GIF
```

**ffmpeg 命令：**
```bash
# 拆帧
ffmpeg -i input.gif -vsync 0 frame_%04d.png

# 重组（高质量调色板模式）
ffmpeg -framerate 10 -i frame_%04d.png \
       -vf "palettegen=stats_mode=diff" palette.png
ffmpeg -framerate 10 -i frame_%04d.png -i palette.png \
       -lavfi "paletteuse=dither=bayer:bayer_scale=5" output.gif
```

**内存优化策略：**
- 不将所有帧加载到内存 → 拆帧到临时目录，逐帧读取推理，写回
- 帧数上限 60 帧，防止恶意超大 GIF
- 推理完成后立即清理临时 PNG 文件

---

### 3.3 抖音表情包模块

#### 热梗获取（三层策略）

```
Layer 1: 内置词库（永远可用）
  └── data/hot_words_builtin.json  → 200+ 条分类热梗
      启动时加载到内存

Layer 2: 聚合热搜 API（推荐启用）
  └── 天行数据 / tophub.today / 其他热搜聚合
      Redis 缓存 TTL = 2 小时
      稳定、结构化、防封

Layer 3: 定向爬虫（可选增强）
  └── playwright 模拟浏览器 → 爬取抖音热榜
      仅在 Layer 2 不可用时触发
```

#### 文字描边效果（Pillow 多遍绘制）

抖音表情包的核心视觉 = **粗体白字 + 黑色描边**。

Pillow 原生不支持 stroke，用**八方向偏移绘制**模拟：

```python
def draw_stroked_text(
    draw: ImageDraw.Draw,
    text: str,
    position: tuple[int, int],
    font: ImageFont.FreeTypeFont,
    text_color: tuple = (255, 255, 255),
    stroke_color: tuple = (0, 0, 0),
    stroke_width: int = 3,
):
    x, y = position
    # 八个方向 + 中心 = 9 次绘制
    offsets = [
        (-1,-1), (-1,0), (-1,1),
        (0,-1),           (0,1),
        (1,-1),  (1,0),  (1,1),
    ]
    for dx, dy in offsets:
        for i in range(stroke_width):
            offset = (i + 1) * 1
            draw.text((x + dx * offset, y + dy * offset), text,
                       font=font, fill=stroke_color)
    # 最后一次在中心绘制白色
    draw.text((x, y), text, font=font, fill=text_color)
```

#### CJK 自动换行

```python
def wrap_text_cjk(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    """逐字符测量宽度，超出 max_width 时换行"""
    lines = []
    current = ""
    for char in text:
        test = current + char
        if font.getbbox(test)[2] > max_width and current:
            lines.append(current)
            current = char
        else:
            current = test
    if current:
        lines.append(current)
    return lines
```

#### 动态字号适配（二分查找）

```python
def fit_font_size(
    text: str, font_path: str,
    max_width: int, max_height: int,
    size_range: tuple[int, int] = (24, 80)
) -> int:
    """二分查找不溢出容器的最大字号"""
    lo, hi = size_range
    best = lo
    while lo <= hi:
        mid = (lo + hi) // 2
        font = ImageFont.truetype(font_path, mid)
        lines = wrap_text_cjk(text, font, max_width)
        total_h = sum(font.getbbox(l)[3] for l in lines)
        if total_h <= max_height:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best
```

---

## 四、项目目录结构

```
ai_made_photo/
├── app/
│   ├── __init__.py
│   ├── main.py                     # FastAPI 入口 + startup + 中间件注册
│   ├── config.py                   # 配置（模型路径、API keys、CORS白名单）
│   ├── middleware/
│   │   ├── __init__.py
│   │   ├── cors.py                 # CORS 配置
│   │   ├── rate_limit.py           # 限流（slowapi）
│   │   └── request_id.py           # X-Request-ID 注入
│   ├── api/v1/
│   │   ├── __init__.py
│   │   ├── anime.py                # /anime/photo, /anime/gif, /anime/styles
│   │   ├── meme.py                 # /meme/generate, /meme/templates
│   │   ├── caption.py              # 🆕 /meme/caption/generate
│   │   └── task.py                 # /task/{id}
│   ├── services/
│   │   ├── __init__.py
│   │   ├── model_registry.py       # ONNX 模型单例管理
│   │   ├── anime_gan.py            # 推理服务（预处理+推理+后处理）
│   │   ├── face_detector.py        # MTCNN 人脸检测
│   │   ├── gif_processor.py        # GIF 拆帧/重组
│   │   ├── meme_generator.py       # 表情包合成引擎
│   │   ├── text_renderer.py        # 文字描边/排版
│   │   ├── caption_generator.py    # 🆕 AI 文案生成（LLM API 封装）
│   │   └── task_manager.py         # 异步任务管理（内存 dict → arq）
│   ├── crawlers/
│   │   ├── __init__.py
│   │   ├── hot_words.py            # 热搜词获取
│   │   └── word_library.py         # 内置词库
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── anime.py                # Pydantic 请求/响应模型
│   │   ├── meme.py
│   │   ├── caption.py              # 🆕 文案生成模型
│   │   └── task.py
│   └── utils/
│       ├── __init__.py
│       ├── image_utils.py
│       └── file_storage.py
├── models/                         # ONNX 模型 (gitignored)
│   ├── v2/
│   │   ├── hayao.onnx
│   │   ├── shinkai.onnx
│   │   ├── paprika.onnx
│   │   └── face_paint_512_v2_0.onnx
│   └── v3/
│       └── AnimeGANv3_PortraitSketch_25.onnx
├── templates/                      # 表情包模板
│   └── tpl_001/
│       ├── config.json
│       └── thumb.png
├── fonts/
│   └── SourceHanSansSC-Bold.otf
├── static/
│   ├── uploads/
│   └── output/
├── data/
│   └── hot_words_builtin.json
├── frontend/                       # 🆕 前端项目（独立部署）
│   └── (React/Vue 项目目录)
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── requirements.txt
├── .env.example                    # 🆕 环境变量模板（API keys 等）
└── README.md
```

---

## 五、开发阶段规划

| 阶段 | 内容 | 预计产出 |
|------|------|---------|
| **Phase 1** (当前) | 设计文档确认 | 本文档 ✅ |
| **Phase 2** | 项目骨架 + 中间件 + 模型下载 + 单图推理 | FastAPI 跑通"上传图→动漫化→返回" |
| **Phase 3** | GIF 处理管线 | 异步 GIF 动漫化可用 |
| **Phase 4** | 表情包模板引擎 + 文字渲染 | 模板选择→输入文案→输出表情包 |
| **Phase 5** | AI 文案生成器（LLM API 集成） | 用户输入心情 → AI 生成多条爆款文案 |
| **Phase 6** | 热梗词库 + CORS/限流 + Docker 部署 | 公网可访问的完整产品闭环 |
| **Phase 7** | 前端 SPA（React/Vue） | 用户可直接访问网站使用全部功能 |

---

## 六、公网部署架构（目标状态）

```
用户浏览器
    │
    ▼
┌──────────┐
│  CDN     │  ← 静态资源 (JS/CSS/图片输出)
└──────────┘
    │
    ▼
┌──────────┐
│ Nginx    │  ← 反向代理 + SSL 终结 + 静态文件
└──────────┘
    │
    ▼
┌──────────┐
│ FastAPI  │  ← API 服务 (uvicorn + gunicorn)
│ :8000    │
└──────────┘
    │
    ├── ONNX Runtime (CPU/GPU)
    ├── FFmpeg (GIF 处理)
    └── Claude API (文案生成)
```

---

> **设计确认**：以上方案基于 AnimeGANv2/v3 的真实 ONNX 推理流程编写。预处理/后处理的数值范围、模型输入尺寸、人脸检测方案均来自官方仓库的 `test.py` / `onnx_infer.py` / HuggingFace demo `model.py`。

---

> **设计确认**：以上方案基于 AnimeGANv2/v3 的真实 ONNX 推理流程编写。预处理/后处理的数值范围、模型输入尺寸、人脸检测方案均来自官方仓库的 `test.py` / `onnx_infer.py` / HuggingFace demo `model.py`。
