# PicSeek v2.1 —— 混合跨模态图片检索微服务

[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-41%20passed-brightgreen.svg)](tests/)
[![Ruff](https://img.shields.io/badge/ruff-0%20errors-success.svg)](https://github.com/astral-sh/ruff)
[![Mypy](https://img.shields.io/badge/mypy-0%20issues-success.svg)](https://github.com/python/mypy)

**PicSeek** 是面向 AIGC 短剧创作的混合跨模态图片检索微服务。输入自然语言描述，结合向量语义相似度与精确标量过滤，从海量素材库中检索最匹配的图片。支持 GPU（Tesla T4）和纯 CPU 两种模式。

---

## 项目结构

`
PicSeek/
├── app.py                     # FastAPI 入口
├── config.py                  # 全局配置（自动检测 GPU/CPU）
├── models/schemas.py          # Pydantic 请求/响应模型
├── database/
│   ├── client.py              # MilvusClient 封装（自动建库建表）
│   ├── dict.py                # 内存实体词典
│   └── search.py              # 混合检索（向量 + like 模糊匹配）
├── embedding/m2_embedding.py  # M2-Encoder 封装
├── services/                  # 业务层（parse / search / index / cache）
├── api/router.py              # FastAPI 路由（6 个端点）
├── scripts/
│   └── import_csv.py          # CSV 批量入库脚本
├── tests/                     # pytest（41/41 通过）
├── run_server.sh              # 服务器启动/停止脚本
├── media_pics.csv             # 素材数据（~3400 条）
├── environment.yml            # Conda 环境（含 CUDA）
└── requirements.txt           # Pip 依赖
`

---

## 服务器部署

### 环境要求

- Ubuntu 22.04（公司服务器）
- Tesla T4 15GB（可选，也支持纯 CPU）
- Conda

### 1. 上传代码

```bash
# 在本地（Windows）
git push

# 在服务器上
cd /usr/bestv/zhangtianyi
git clone <repo_url> PicSeek
cd PicSeek
```

### 2. 创建环境

```bash
conda env create -f environment.yml
conda activate m2-encoder
pip install -r requirements.txt
```

### 3. 导入数据（仅需一次）

数据库（Milvus Collection）**首次启动时自动创建**，无需手动建表。

导入 media_pics.csv 中的 ~3400 条素材：

```bash
conda activate m2-encoder
python scripts/import_csv.py
```

此脚本会：
- 从内网 HTTP 下载每张图片 → 本地缓存
- M2-Encoder 编码为 768 维向量
- 自动跳过已入库的图片（断点续传安全）

> 首次运行约需 30-60 分钟（3400 张 × ~1s/张 CPU），GPU 模式约 5-10 分钟。

### 4. 启动服务

```bash
bash run_server.sh start    # 启动
bash run_server.sh status   # 查看状态
bash run_server.sh stop     # 停止
bash run_server.sh restart  # 重启
```

服务运行于 http://<服务器IP>:8080，API 文档在 /docs。

---

## API 说明

| 方法 | 端点 | 说明 |
|------|------|------|
| POST | /api/v1/parse | 解析描述 → 返回建议过滤器 |
| POST | /api/v1/search/text | 混合文搜图（向量 + 标量） |
| POST | /api/v1/search/feedback | 获取结果图片的原始 prompt |
| POST | /api/v1/index | 单张图片入库 |
| GET | /api/v1/stats | 数据库统计 |
| GET | /api/v1/health | 健康检查 |

---

## 本地开发（Windows）

```bash
# conda 环境（CPU only，不需要 GPU）
conda env create -f environment.yml
conda activate m2-encoder
pip install -r requirements.txt

# 测试
pytest tests/ -v

# 代码质量
ruff check . && mypy database/ services/ api/ --ignore-missing-imports
```

---

## 技术栈

| 组件 | 选型 | 说明 |
|------|------|------|
| 多模态模型 | M2-Encoder-0.4B | 768 维，中英双语 |
| 向量数据库 | Milvus Lite | 嵌入式，零运维 |
| API 框架 | FastAPI | 自动 OpenAPI 文档 |
| GPU 推理 | CUDA 12.7 + Tesla T4 | 自动检测，无 GPU 则用 CPU |

---

## 版本

| 版本 | 变更 |
|------|------|
| v1.0 | Milvus Lite + Gradio，本地单机 |
| v1.1 | Nginx 静态托管 |
| **v2.0** | 阿里云 ADB + FastAPI |
| **v2.1** | 迁回 Milvus Lite，支持 GPU，服务器部署 |

---

## 许可证

MIT
