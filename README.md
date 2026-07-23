# PicSeek v2 —— 混合跨模态图片检索微服务

[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-38%20passed-brightgreen.svg)](tests/)
[![Ruff](https://img.shields.io/badge/ruff-0%20errors-success.svg)](https://github.com/astral-sh/ruff)
[![Mypy](https://img.shields.io/badge/mypy-0%20issues-success.svg)](https://github.com/python/mypy)

**PicSeek** 是一个面向 AIGC 内容生产管线的混合跨模态图片检索微服务。用户输入自然语言描述，系统结合向量相似度（ANN）与精确标量过滤 + 正则匹配，从海量素材库中检索语义最匹配的图片。

v2 将底层数据库从本地 Milvus Lite 升级为 **阿里云 AnalyticDB PostgreSQL（pgvector）**，支持生产级混合检索（向量 + 标量）。

---

## 特性

- **文搜图**：自然语言查询，返回视觉语义最相关的图片
- **混合检索**：向量 ANN → 标量过滤 → 正则模糊匹配，逐层精筛
- **实体提取**：自动识别用户描述中的场景/角色/道具名称
- **Prompt 反查**：对任意检索结果，可追溯其原始生成提示词
- **纯 CPU**：M²-Encoder 完全在 CPU 上推理，无需 GPU
- **FastAPI 微服务**：RESTful API，自动生成 OpenAPI 文档
- **全异步 I/O**：asyncpg 连接池 + httpx 异步下载

---

## 快速开始

### 环境准备

- Python 3.10
- Conda 环境 m2-encoder（见 environment.yml）
- 阿里云 AnalyticDB PostgreSQL 访问权限（需内网/VPN）

### 安装依赖

```bash
conda env create -f environment.yml
conda activate m2-encoder
pip install -r requirements.txt
```

### 数据库初始化

目标库需已存在 media_pics 表，且启用 vector 扩展。在数据库上执行以下 DDL（仅需一次）：

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

ALTER TABLE media_pics ADD COLUMN IF NOT EXISTS pic_vec VECTOR(768);
ALTER TABLE media_pics ADD COLUMN IF NOT EXISTS indexed_at TIMESTAMP;

CREATE INDEX IF NOT EXISTS idx_pic_vec ON media_pics USING hnsw (pic_vec vector_l2_ops);
-- 完整索引列表见 PicSeek_v2_设计文档.md 第七章
```

### 启动服务

```bash
python app.py
```

服务运行于 http://0.0.0.0:8080。浏览器打开 http://localhost:8080/docs 可查看交互式 API 文档。

---

## API 参考

| 方法 | 端点 | 说明 |
|--------|----------|-------------|
| POST | /api/v1/parse | 解析描述 → 返回建议过滤器（图片类型 + 实体提取） |
| POST | /api/v1/search/text | 混合文搜图（向量 + 标量 + 正则） |
| POST | /api/v1/search/feedback | 获取某张结果图的原始 prompt |
| POST | /api/v1/index | 索引单张图片（下载 → 编码 → 入库） |
| GET | /api/v1/stats | 数据库统计（总数、已索引数、按 forge_type 分布） |
| GET | /api/v1/health | 健康检查（数据库连通性、模型状态、实体数） |

### 检索流程（端到端）

1. 用户输入描述 → POST /parse 返回写死的图片类型选项（场景/角色/道具）+ 动态提取的实体词
2. 用户选择类型 + 可选实体过滤 → POST /search/text 带向量 + 标量条件查询
3. 结果按余弦相似度排序，用户可对任意结果调用 GET /search/feedback 获取原 prompt
4. 不满意时，用户可基于 prompt 微调后重新生成

---

## 项目结构

```
PicSeek/
├── app.py                      # FastAPI 入口（lifespan + router）
├── config.py                   # 全局配置（数据库、模型、API）
├── models/
│   └── schemas.py              # Pydantic 请求/响应模型
├── database/
│   ├── client.py               # asyncpg 连接池
│   ├── dict.py                 # 内存实体词典
│   └── search.py               # SQL 模板 + 标量过滤逻辑
├── embedding/
│   └── m2_embedding.py         # M²-Encoder 封装（文本 + 图片编码）
├── services/
│   ├── parse_service.py        # 实体提取（含上下文扩展）
│   ├── search_service.py       # 混合检索（向量 + 标量 + 正则）
│   ├── index_service.py        # 图片下载 → 编码 → 数据库 UPSERT
│   └── cache_service.py        # 基于 MD5 的本地图片缓存
├── api/
│   └── router.py               # FastAPI 路由（6 个端点）
├── tests/                      # pytest 单元测试（38/38 通过）
├── pics/                       # 本地参考图片
├── reference/                  # Mentor 参考代码（不参与运行）
├── tasks/                      # 任务拆解与进度追踪
├── .cache/                     # 模型缓存 + 图片缓存
├── logs/                       # 应用日志
├── eval/                       # 评估框架（v1 遗留）
├── PicSeek_v2_设计文档.md       # 架构设计文档
├── PicSeek介绍文档.md           # 原始项目介绍
└── prompt.md                   # Vibe Coding 编排规范
```

---

## 运行测试

```bash
# 非数据库依赖测试（models、database 逻辑、带 mock 的 services）
pytest tests/test_models.py tests/test_database.py tests/test_parse_service.py tests/test_search_service.py -v

# 代码质量
ruff check models/ database/ services/ api/ config.py app.py
mypy models/ database/ services/ api/ config.py app.py --ignore-missing-imports
```

**测试结果**：38/38 通过 | ruff 0 错误 | mypy 0 问题

---

## 技术栈

| 组件 | 选型 | 说明 |
|-----------|-----------|-------|
| 多模态模型 | M²-Encoder-0.4B | 768 维，中英双语，CPU 推理 |
| 向量数据库 | 阿里云 ADB（pgvector） | 混合向量 + 标量检索 |
| 关系型数据库 | PostgreSQL（asyncpg） | 连接池，异步 I/O |
| API 框架 | FastAPI + uvicorn | 自动生成 OpenAPI 文档 |
| 图片缓存 | 本地 MD5 索引缓存 | 减少重复下载 |
| HTTP 客户端 | httpx | 异步图片下载 |

---

## 数据库连接说明

阿里云 AnalyticDB PostgreSQL 实例部署在公司内网（IP：30.100.0.1）。连接前需确保已接入公司 VPN 并将本地 IP 加入白名单。

连接字符串（在 config.py 中配置）：
`
postgresql://media_prod:<password>@gp-uf6p5c7b319lzzn10o-master.gpdb.rds.aliyuncs.com:5432/media_info_test
`

---

## 版本演进

| 版本 | 变更 |
|--------|-------|
| v1.0 | Milvus Lite + Gradio，本地单机图文检索 |
| v1.1 | 增加 Nginx 静态托管、Ctrl+C 清理优化 |
| **v2.0** | 迁移至阿里云 ADB + FastAPI 微服务，支持混合检索 |

---

## 许可证

MIT
