# PicSeek — 本地跨模态图文检索

[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-30%20passed-brightgreen.svg)](tests/)
[![Ruff](https://img.shields.io/badge/ruff-0%20errors-success.svg)](https://github.com/astral-sh/ruff)
[![Mypy](https://img.shields.io/badge/mypy-0%20issues-success.svg)](https://github.com/python/mypy)

基于 **M²-Encoder + Milvus Lite + Gradio** 的本地图片语义检索系统。输入文字描述或上传参考图，秒级返回本地图库中语义最相似的图片。纯 CPU 运行，所有数据不离开本机。

---

## ✨ 特性

- **文搜图**：输入自然语言描述，检索视觉相似图片
- **图搜图**：上传参考图片，找到构图/内容相近的素材
- **跨模态**：文本和图片在同一向量空间，直接比较
- **纯本地**：模型、数据库、图片全部在本机，隐私安全
- **CPU-Only**：无需 GPU，普通电脑即可运行
- **可选 Nginx**：静态图片 HTTP 托管，方便外部访问

---

## 🚀 快速开始

### 环境准备

```bash
# 方式一：conda（推荐）
conda env create -f environment.yml
conda activate m2-encoder

# 方式二：pip
pip install -r requirements.txt
```

### 准备图片

把你想要检索的图片放进 `pics/` 目录：

```
pics/
├── sunset_beach.jpg
├── cyberpunk_city.png
└── cute_cat.webp
```

### 启动

```bash
python app.py
```

首次启动会下载并加载 M2-Encoder 模型（约 30-60 秒）。然后浏览器打开 `http://localhost:7860`：

1. **素材管理** Tab → 点「扫描新图片并入库」
2. **文搜图** Tab → 输入文字检索
3. **图搜图** Tab → 上传图片检索

按 `Ctrl+C` 自动清理退出。

---

## 📖 使用指南

### 三个 Tab

| Tab | 功能 | 操作 |
|-----|------|------|
| 文搜图 | 用文字描述搜图 | 输入 `日落海滩` → 回车 → 查看结果 |
| 图搜图 | 用参考图片搜图 | 拖拽上传图片 → 自动检索 |
| 素材管理 | 管理图片库 | 显示总数 → 一键增量入库 |

### CLI 参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--port` | Gradio Web 端口 | 7860 |
| `--reset-db` | 重建向量数据库 | 关闭 |
| `--share` | 生成公网临时链接 | 关闭 |
| `--no-nginx` | 禁用 Nginx | 关闭 |
| `--nginx-port` | Nginx 端口 | 8089 |
| `--install-nginx-guide` | 显示 Nginx 安装指引 | — |

```bash
# 换了一批图片，重建数据库
python app.py --reset-db

# 自定义端口
python app.py --port 8888
```

### Nginx 静态托管（可选）

让你的图片可通过 HTTP 直接访问，方便集成其他工具。

```bash
# 显示安装指引
python app.py --install-nginx-guide
```

简要步骤：
1. 下载 [nginx for Windows](http://nginx.org/en/download.html)（stable 版）
2. 将 `nginx.exe` 和 `conf/mime.types` 复制到项目的 `nginx/` 目录
3. 重启 `python app.py`

### 常见问题

| 问题 | 解决 |
|------|------|
| 检索结果为空 | 先去「素材管理」Tab 点入库 |
| 端口被占用 | v1.1 已自动清理，无需手动处理 |
| 入库慢 | 正常现象，每张图 CPU 编码约 2-5 秒，增量入库不重复 |
| 想换图片 | 清空 `pics/` → `python app.py --reset-db` → 重新入库 |

---

## 📁 项目结构

```
PicSeek/
├── app.py                     # 主入口
├── config.py                  # 全局配置
├── nginx_manager.py           # Nginx 生命周期管理
├── embedding/                 # M2-Encoder 向量化封装
├── database/                  # Milvus Lite 数据库封装
├── pipeline/                  # 图片扫描 & 入库流程
├── webui/                     # Gradio Web 界面
├── utils/                     # 日志工具
├── nginx/                     # Nginx 配置
│   └── conf/nginx.conf
├── tests/                     # pytest 单元测试 (30 tests)
├── pics/                      # ★ 把你的图片放这里
├── reference/                 # Mentor 参考代码（不参与运行）
├── .cache/                    # ModelScope 模型缓存
├── environment.yml            # Conda 环境配置
├── requirements.txt           # Pip 依赖列表
├── PicSeek设计文档.md          # 技术设计文档
├── tasks/                     # 任务清单 & 进度追踪
└── prompt.md                  # Vibe Coding 编排
```

---

## 🧪 运行测试

```bash
# 全量测试（不含 embedding，约 30s）
pytest tests/test_logger.py tests/test_milvus_client.py tests/test_indexer.py tests/test_webui.py tests/test_app.py -v

# Embedding 测试（含模型加载，约 60s）
pytest tests/test_embedding.py -v --timeout=300

# 代码规范
ruff check config.py embedding/ database/ pipeline/ webui/ app.py utils/ nginx_manager.py

# 类型检查
mypy --ignore-missing-imports --follow-imports=skip config.py app.py utils/logger.py database/milvus_client.py pipeline/indexer.py webui/search_ui.py nginx_manager.py
```

---

## 🛠 技术栈

| 组件 | 选型 | 说明 |
|------|------|------|
| 多模态模型 | [M²-Encoder-0.4B](https://www.modelscope.cn/models/M2Cognition/M2-Encoder) | 768 维，中英双语图文对齐 |
| 向量数据库 | [Milvus Lite](https://milvus.io/) | 嵌入式，数据存本地 SQLite |
| Web 界面 | [Gradio](https://gradio.app/) | 零前端开发 |
| 静态文件 | Nginx（可选） | http://localhost:8089/pic/ |
| 框架 | PyTorch 2.5 (CPU) | 纯 CPU 推理 |

---

## 🗺 Roadmap

### 功能增强
- [ ] 相似度阈值过滤（min_score 滑块）
- [ ] 图片预览点击放大
- [ ] 入库进度持久化 & 断点续传
- [ ] 子文件夹递归扫描
- [ ] 已入库图片删除/管理
- [ ] 入库结果缩略图可视化
- [ ] 多模态检索融合（文字 + 图片加权）

### 性能优化
- [ ] True batch inference（当前逐张编码）
- [ ] 入库前图片 resize 预处理
- [ ] Milvus 索引参数调优（十万级图库）

### 工程健壮性
- [ ] 升级 pytorch_lightning 以移除 pkg_resources shim
- [ ] 配置文件外置（YAML / 环境变量）
- [ ] 入库异常恢复（WAL / 事务）

### 部署运维
- [x] Nginx 静态托管 (v1.1)
- [ ] Docker 化
- [ ] 系统托盘 / 开机自启
- [ ] 模型热切换（1B / 10B，需 GPU）

### OCR
- [ ] 启用 OCR 字段（schema 已预留）
- [ ] OCR + 语义混合检索

---

## 📄 License

MIT

---

> **当前版本**: v1.1 | **测试**: 30 passed | **mypy**: 0 issues | **ruff**: 0 errors