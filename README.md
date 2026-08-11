# PicSeek v2.1 —— 混合跨模态图片检索微服务（多租户）

[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-41%20passed-brightgreen.svg)](tests/)
[![Ruff](https://img.shields.io/badge/ruff-0%20errors-success.svg)](https://github.com/astral-sh/ruff)
[![Mypy](https://img.shields.io/badge/mypy-0%20issues-success.svg)](https://github.com/python/mypy)

**PicSeek** 是面向 AIGC 短剧创作的混合跨模态图片检索微服务。输入自然语言描述，结合向量语义相似度与精确标量过滤，从海量素材库中检索最匹配的图片。支持多公司数据隔离（多租户）、GPU（Tesla T4）和纯 CPU 两种模式。

---

## 快速开始

### 服务器部署

```bash
# 1. 导入数据（仅需一次，~30-60 分钟）
conda activate m2-encoder
python scripts/import_csv.py

# 2. 启动服务
bash run_server.sh start
```

启动后访问：

| 地址 | 说明 |
|------|------|
| `http://<IP>:7860/` | **Gradio 检索 UI**（可视化搜索界面，端口 7860）
| `http://<IP>:7860/docs` | Swagger API 文档 |
| `http://<IP>:7860/api/v1/health` | 健康检查 |

### Gradio 检索 UI

打开 `http://<IP>:7860/` 即可使用图形化搜索界面：

1. 输入 **Company ID**（必填，多租户隔离）
2. 选择 **Category**（场景 / 角色 / 道具）
3. 可选输入 **Entity**（实体名模糊匹配）
4. 输入 **自然语言查询**（如"萧炎的面馆"）
5. 点击 Search 查看匹配结果

> 图片通过服务端代理下载内网资源并转为 base64 渲染，浏览器无需直接访问内网。

---

## 项目结构

```
PicSeek/
├── app.py                     # FastAPI 入口（含 Gradio UI）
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
├── media_pics.csv             # 素材数据
├── environment.yml            # Conda 环境（含 CUDA）
└── requirements.txt           # Pip 依赖
```

---

## 服务器部署（详细）

### 环境要求

- Ubuntu 22.04
- Tesla T4 15GB（可选，也支持纯 CPU）
- Miniconda / Anaconda

### 1. 上传代码

```bash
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

### 3. 导入数据

数据库（Milvus Collection）**首次启动时自动创建**，无需手动建表。

```bash
conda activate m2-encoder
python scripts/import_csv.py
```

此脚本会：
- 从内网 HTTP 下载每张图片 → 本地缓存
- M2-Encoder 编码为 768 维向量
- 自动跳过已入库的图片（断点续传安全）

> 首次运行：GPU 模式约 5-10 分钟，CPU 模式约 30-60 分钟。

### 4. 启动服务

```bash
bash run_server.sh start    # 启动
http://10.47.182.30:8080/   #百视通内网启动网址
bash run_server.sh status   # 查看状态
bash run_server.sh stop     # 停止
bash run_server.sh restart  # 重启
```


---

## Docker 部署（推荐）

本地构建镜像 → 传至服务器 → 一键启动，无需在服务器上配置 Conda 环境。

### 1. 本地构建镜像（Windows / macOS）

```bash
docker build -t picseek:v2.1 .
```

### 2. 导出并上传至服务器

```bash
docker save picseek:v2.1 -o picseek_v2.1.tar
scp picseek_v2.1.tar zhangtianyi@10.47.182.30:~/PicSeek/
```

> 若 scp 无法解析主机名，用服务器 IP 代替（如 `10.47.182.30`）。也可用 WinSCP 等工具传输。

### 3. 服务器加载镜像

```bash
cd ~/PicSeek
git pull origin codex/docker          # 拉取最新 docker-compose.yml
docker load -i picseek_v2.1.tar        # 加载镜像（约 1-2 分钟）
```

### 4. 启动服务

```bash
docker-compose up -d                   # 后台启动
```

### 5. 验证

```bash
curl http://localhost:8080/api/v1/health
# 浏览器访问: http://10.47.182.30:8080/
```

### 常用命令

```bash
docker-compose up -d        # 启动
docker-compose down         # 停止
docker-compose logs -f      # 查看日志
docker-compose restart      # 重启
```

> **注意**：首次启动前需确保 `milvus_data/` 数据已就绪（通过 `python scripts/import_csv.py` 导入）。Docker 容器通过卷映射直接使用宿主机已入库的数据库。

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

### 多租户隔离

所有检索请求必须携带 `company_id`：

```json
POST /api/v1/search/text
{
  "query": "萧炎的面馆",
  "top_k": 10,
  "filters": {
    "company_id": "1",
    "category": "场景",
    "world_forge_name_regex": "面馆"
  }
}
```

缺少 `company_id` 返回 400。

---

## 本地开发（Windows）

```bash
conda activate m2-encoder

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
| API 框架 | FastAPI + Gradio | REST API + 可视化检索 UI |
| GPU 推理 | CUDA 12.7 + Tesla T4 | 自动检测，无 GPU 则用 CPU |

---

## 版本

| 版本 | 变更 |
|------|------|
| v1.0 | Milvus Lite + Gradio，本地单机 |
| v1.1 | Nginx 静态托管 |
| v2.0 | 阿里云 ADB + FastAPI |
| **v2.1** | 迁回 Milvus Lite，支持 GPU，服务器部署，Gradio UI |

---

## 许可证

MIT
