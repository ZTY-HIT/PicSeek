# PicSeek 设计文档

> 版本: v1.0 | 平台: Windows CPU-only | 最后更新: 2026-07-13

---

## 一、项目目标

本地跨模态图文素材检索系统。用户在 Gradio Web 界面**输入文字描述**或**上传参考图片**，系统基于 M2-Encoder 多模态模型生成统一语义向量，在 Milvus Lite 向量数据库中完成相似度匹配，返回本地图库内语义/视觉最相近的 Top-K 图片。

**核心约束：**
- 纯本地运行，所有数据不离开本机
- CPU-only 推理（无 GPU / CUDA 依赖）
- Python 3.8+ 环境，Windows 10/11

---

## 二、技术选型与版本

| 组件 | 选型 | 版本/规格 | 说明 |
|------|------|-----------|------|
| 多模态模型 | M2-Encoder-0.4B | checkpoint: `m2_encoder_0.4B.ckpt` (~1.49 GB) | 中文/英文双语图文对齐模型，文本与图片向量在同一特征空间 |
| 向量维度 | — | **768** | M2-Encoder-0.4B 的 `cls_vlffn_feats` 输出维度 |
| 向量归一化 | L2 Normalize | — | 代码中 `F.normalize()`，输出即单位向量 |
| 相似度度量 | **内积 (IP)** | — | 归一化后内积等价于余弦相似度，Milvus HNSW 索引配合 IP 度量 |
| 向量数据库 | **Milvus Lite** | pymilvus >= 2.4.x | 嵌入式运行，无需 Docker/服务端，数据持久化到本地 SQLite 文件 |
| Web 界面 | **Gradio** | >= 4.x | `gr.Interface` / `gr.Blocks`，`gr.Gallery` 直接加载本地图片 |
| 深度学习框架 | PyTorch | 2.0.0 (CPU) | 纯 CPU 推理，`flash_attn: false`, `precision: 32` |
| 模型加载 | modelscope + vlmo | — | 模型缓存至 `D:\Best_TV\PicSeek\.cache\modelscope` |
| 图片处理 | Pillow | >= 9.x | 统一转 RGB 后送入 img_processor |
| 图片存储 | 本地磁盘 | `D:\Best_TV\PicSeek\pics\` | 原始素材目录 |
| 图片访问 | Gradio 直读本地路径 | — | **v1 不加 Nginx**，Gradio `gr.Gallery` 接受 `(路径, 标签)` 元组列表 |

---

## 三、项目模块结构

```
D:\Best_TV\PicSeek\
├── PicSeek介绍文档.md              # 原始需求文档（只读，不再修改）
├── PicSeek设计文档.md              # 本文件：可执行设计文档
├── app.py                          # Gradio 主入口，启动 Web 服务
├── config.py                       # 全局配置（路径、模型参数、Milvus 连接参数）
│
├── embedding/                      # 向量化模块
│   ├── __init__.py
│   └── m2_embedding.py             # M2-Encoder 封装：图片/文本 -> 768维向量
│
├── database/                       # 数据库模块
│   ├── __init__.py
│   └── milvus_client.py            # Milvus Lite 客户端：建库、插入、检索
│
├── pipeline/                       # 业务流程编排
│   ├── __init__.py
│   └── indexer.py                  # 素材入库：扫描 pics/ -> 向量化 -> 写入 Milvus
│
├── webui/                          # Gradio 界面
│   ├── __init__.py
│   └── search_ui.py                # 搜索界面定义：文搜图 + 图搜图两个 Tab
│
├── utils/                          # 工具模块
│   ├── __init__.py
│   └── logger.py                   # 日志配置（Windows 路径适配）
│
├── pics/                           # 本地图片素材目录（用户放入图片）
│   └── *.jpg / *.png / *.webp
│
├── Ant-Multi-Modal-Framework/      # M2-Encoder 框架代码（只读依赖）
│   └── prj/M2_Encoder/
│       ├── configs/Encoder_0.4B.json
│       └── vlmo/                   # 模型定义 + tokenizer
│
├── .cache/                         # ModelScope 模型缓存（只读，勿手动修改）
│   └── modelscope/models/M2Cognition--M2-Encoder/
│       └── snapshots/master/
│           ├── m2_encoder_0.4B.ckpt
│           └── vlmo/Encoder_0.4B.json
│
└── milvus_data/                    # Milvus Lite 持久化数据目录（自动生成，加入 .gitignore）
    └── picseek.db                  # SQLite 文件（Milvus Lite 底层存储）
```

**依赖关系：**
```
app.py          <- webui/search_ui.py    <- pipeline/indexer.py
                                         <- embedding/m2_embedding.py  <- Ant-Multi-Modal-Framework/vlmo
                                         <- database/milvus_client.py  <- pymilvus (Milvus Lite)
                <- config.py
                <- utils/logger.py
```

---

## 四、配置文件设计 (`config.py`)

```python
# config.py

import os

# ===== 项目根目录 =====
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ===== 模型路径 =====
ANTMMF_ROOT = os.path.join(PROJECT_ROOT, "Ant-Multi-Modal-Framework")
M2_ENCODER_DIR = os.path.join(ANTMMF_ROOT, "prj", "M2_Encoder")
MODEL_CONFIG_PATH = os.path.join(M2_ENCODER_DIR, "configs", "Encoder_0.4B.json")
MODEL_CACHE_DIR = os.path.join(PROJECT_ROOT, ".cache", "modelscope")
MODEL_SCOPE_CACHE = MODEL_CACHE_DIR

# ===== 图片素材 =====
IMAGE_DIR = os.path.join(PROJECT_ROOT, "pics")
SUPPORTED_FORMATS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# ===== Milvus Lite =====
MILVUS_DATA_DIR = os.path.join(PROJECT_ROOT, "milvus_data")
MILVUS_DB_FILE = os.path.join(MILVUS_DATA_DIR, "picseek.db")
COLLECTION_NAME = "picseek_images"

# ===== 模型推理 =====
DEVICE = "cpu"
EMBEDDING_DIM = 768
FLASH_ATTN = False
PRECISION = 32

# ===== 检索 =====
DEFAULT_TOP_K = 20
MAX_BATCH_SIZE = 32

# ===== 日志 =====
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
LOG_FILE = "picseek.log"
LOG_MAX_BYTES = 10 * 1024 * 1024
LOG_BACKUP_COUNT = 5
```

---

## 五、Milvus Collection Schema

### 5.1 字段设计

Collection 名: `picseek_images`

| 字段名 | 类型 | 约束 | 说明 |
|--------|------|------|------|
| `id` | INT64 | 主键，自增 | Milvus 自动生成 |
| `filename` | VARCHAR(512) | — | 原始文件名（相对于 `pics/` 的路径） |
| `pic_vec` | FLOAT_VECTOR(768) | — | 图片的 768 维语义向量（L2 归一化后） |
| `ocr_text` | VARCHAR(2048) | 可空，默认 `""` | **预留字段**：OCR 文本，v1 填空字符串 |
| `file_size` | INT64 | — | 文件大小（字节），用于 debug / 过滤 |
| `created_at` | INT64 | — | 入库时间戳（Unix 秒） |

### 5.2 索引参数

```python
INDEX_PARAMS = {
    "field_name": "pic_vec",
    "index_type": "HNSW",
    "metric_type": "IP",
    "params": {"M": 16, "efConstruction": 200}
}

SEARCH_PARAMS = {
    "metric_type": "IP",
    "params": {"ef": 64}
}
```

### 5.3 Milvus Lite 连接方式

```python
# database/milvus_client.py
from pymilvus import MilvusClient

client = MilvusClient(uri="milvus_data/picseek.db")
```

---

## 六、模型加载流程

### 6.1 初始化顺序

```
1. 设置环境变量:
   os.environ["MODELSCOPE_CACHE"] = config.MODEL_SCOPE_CACHE

2. 添加 sys.path:
   sys.path.insert(0, config.ANTMMF_ROOT)
   sys.path.insert(0, config.M2_ENCODER_DIR)

3. chdir 到 M2_ENCODER_DIR（tokenizer 相对路径依赖）

4. 读取 JSON 配置，覆盖 flash_attn=False, precision=32

5. 调用 load_from_config(cfg_dict) 加载模型

6. model.to("cpu").eval()

7. 恢复原始 cwd
```

### 6.2 关键注意事项

- `load_from_config` 来自 `vlmo.utils.beit_utils`，依赖 chdir 到 `M2_Encoder/` 才能正确解析 tokenizer 路径
- 输出向量需 `F.normalize(dim=-1)` 转为单位向量后存入 Milvus
- 模型单例模式：全局只加载一次，`app.py` 启动时初始化

---

## 七、核心业务流程

### 7.1 素材入库流程 (`pipeline/indexer.py`)

```
输入: pics/ 目录路径
-------------------------------------------------------
1. 扫描 pics/ 目录
   - glob 遍历所有支持格式的图片
   - 查询 Milvus 中已有 filename，取差集得增量列表

2. 分批处理（BATCH_SIZE=32）
   for batch in chunked(new_images, BATCH_SIZE):
       2a. 图片预处理: Image.open(f).convert("RGB")
       2b. 向量化: embedding_model.encode_images(batch) -> [N, 768]
       2c. L2 归一化
       2d. 组装数据:
           [
             {"filename": ..., "pic_vec": ..., "ocr_text": "", "file_size": ..., "created_at": ...},
             ...
           ]
       2e. client.insert(COLLECTION_NAME, data)

3. 日志: "入库完成: 新增 X 张, 跳过 Y 张已存在"
```

### 7.2 在线检索流程 (`webui/search_ui.py`)

**模式 A: 文搜图**
```
1. 用户输入文本 query -> text
2. embedding_model.encode_text(text) -> 向量 [768]
3. client.search(query_vec, top_k=K) -> [(filename, distance), ...]
4. filename 转绝对路径，构造 (路径, "相似度: 0.xxxx") 元组
5. gr.Gallery 渲染
```

**模式 B: 图搜图**
```
1. 用户上传图片 -> PIL.Image
2. embedding_model.encode_image(pil_img) -> 向量 [768]
3. client.search(query_vec, top_k=K) -> [(filename, distance), ...]
4. gr.Gallery 渲染
```

### 7.3 检索结果格式

```python
# 返回给 gr.Gallery 的格式:
results = [
    ("D:/Best_TV/PicSeek/pics/photo1.jpg", "相似度: 0.9521"),
    ("D:/Best_TV/PicSeek/pics/photo2.jpg", "相似度: 0.8934"),
    ...
]
```

---

## 八、Gradio 界面设计

### 8.1 布局

```
+-- PicSeek 本地图文检索 --------------------------+
|  [文搜图]  [图搜图]  [素材管理]                     |
|                                                   |
|  Tab 1: 文搜图                                    |
|  +---------------------------------------------+  |
|  | 输入文字描述: [________________]  [检索]     |  |
|  | Top-K: [20 v]                               |  |
|  +---------------------------------------------+  |
|  | 检索结果 (Gallery):                          |  |
|  | +------+ +------+ +------+ +------+        |  |
|  | | img1 | | img2 | | img3 | | img4 |        |  |
|  | |0.952 | |0.893 | |0.871 | |0.834 |        |  |
|  | +------+ +------+ +------+ +------+        |  |
|  +---------------------------------------------+  |
|                                                   |
|  Tab 2: 图搜图                                    |
|  +---------------------------------------------+  |
|  | 上传参考图片: [选择文件]                      |  |
|  | Top-K: [20 v]                               |  |
|  +---------------------------------------------+  |
|  | 检索结果 (Gallery):                          |  |
|  +---------------------------------------------+  |
|                                                   |
|  Tab 3: 素材管理                                  |
|  +---------------------------------------------+  |
|  | 当前图库: X 张图片                           |  |
|  | [扫描新图片并入库]  进度: |||||||||  80%    |  |
|  | [查看已入库图片列表]                          |  |
|  +---------------------------------------------+  |
+---------------------------------------------------+
```

### 8.2 交互细节

- **文搜图**: 支持中文/英文，回车键触发检索
- **图搜图**: 支持拖拽上传，上传后自动触发检索
- **Top-K**: 下拉选择 10/20/50/100
- **相似度**: 每张结果图下方标注内积分数
- **素材管理**: 显示图库总数，一键增量入库按钮，显示进度条

---

## 九、异常与边界情况处理

| 场景 | 处理策略 |
|------|---------|
| 图片格式不支持 | 跳过并 WARNING 日志，继续处理后续图片 |
| 图片文件损坏 | `Image.open()` 异常 -> 捕获，WARNING 日志，跳过 |
| 超大图片(>50MB) | 跳过并 WARNING（PIL 加载全图可能 OOM），阈值可配置 |
| 空目录(无图片) | INFO 日志 "图库为空"，Gradio 显示友好提示 |
| 重复入库 | 按 filename 去重，已存在的跳过 |
| 模型加载失败 | CRITICAL 日志 + `sys.exit(1)`，Gradio 启动前检查 |
| Milvus 数据库文件损坏 | 提供 `--reset-db` CLI 参数重建数据库 |
| 检索时图库为空 | 返回空列表，Gradio 显示 "图库暂无图片，请先入库" |

---

## 十、执行路线图

| 阶段 | 任务 | 产出 |
|------|------|------|
| **Phase 1** | 模型封装 | `embedding/m2_embedding.py` 可独立测试 |
| **Phase 2** | 数据库封装 | `database/milvus_client.py` 可独立测试 |
| **Phase 3** | 入库流程 | `pipeline/indexer.py` 可独立运行 |
| **Phase 4** | Gradio 界面 | `webui/search_ui.py` + `app.py` 可启动 |
| **Phase 5** | 端到端联调 | 在 pics/ 放入图片 -> 入库 -> 检索 -> 验证结果 |

---

## 十一、附录

### A. M2-Encoder 关键路径速查

| 项目 | 路径 |
|------|------|
| 框架根目录 | `Ant-Multi-Modal-Framework/` |
| 模型 checkpoint | `.cache/modelscope/models/M2Cognition--M2-Encoder/snapshots/master/m2_encoder_0.4B.ckpt` |
| 模型 JSON 配置 | `Ant-Multi-Modal-Framework/prj/M2_Encoder/configs/Encoder_0.4B.json` |
| vlmo 模块 | `Ant-Multi-Modal-Framework/prj/M2_Encoder/vlmo/` |
| tokenizer 目录 | `Ant-Multi-Modal-Framework/prj/M2_Encoder/vlmo/tokenizer/` |

### B. .gitignore 建议

```
# Milvus 数据 (运行时生成)
milvus_data/

# 日志
logs/

# Python
__pycache__/
*.pyc

# 模型缓存 (太大，不应提交)
.cache/

# IDE
.vscode/
.idea/

# 图片素材 (示例图片如需保留请单独添加例外)
pics/*
!pics/.gitkeep
```