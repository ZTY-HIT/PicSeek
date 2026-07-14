# PicSeek — 本地跨模态图文检索

基于 **M²-Encoder + Milvus Lite + Gradio** 的本地图片语义检索系统。输入文字描述或上传参考图，秒级返回本地图库中语义最相似的图片。纯 CPU 运行，所有数据不离开本机。

## v1.1 更新日志

- **Ctrl+C 优雅退出**：信号处理 + atexit 钩子，自动清理 Milvus Lite 和端口占用，不会再出现重启 localhost 失败的问题
- **Nginx 静态图片托管（可选）**：
ginx_manager.py 管理 Nginx 生命周期，图片可通过 http://localhost:8089/pic/xxx.jpg 访问。未安装 Nginx 时自动降级为本地路径模式
- **新增 CLI 参数**：--no-nginx（禁用 Nginx）、--nginx-port（自定义端口）、--install-nginx-guide（显示安装指引）

## 快速开始

```powershell
conda activate m2-encoder
cd D:\Best_TV\PicSeek
python app.py
```

浏览器打开 `http://localhost:7860`，在「素材管理」Tab 入库，然后切换到「文搜图」或「图搜图」开始检索。

## 项目结构

```
PicSeek/
├── app.py                    # 主入口
├── config.py                 # 全局配置
├── embedding/                # M2-Encoder 向量化
├── database/                 # Milvus Lite 封装
├── pipeline/                 # 素材入库流程
├── webui/                    # Gradio 界面
├── utils/                    # 日志工具
├── tests/                    # pytest 测试 (41 tests)
├── pics/                     # 本地图片素材
├── Ant-Multi-Modal-Framework/ # M2-Encoder 模型框架
├── .cache/                   # ModelScope 模型缓存
├── PicSeek设计文档.md         # 技术设计
├── tasks/                    # 任务清单 (全部完成)
└── prompt.md                 # Vibe Coding 编排
```

## 技术栈

| 组件 | 选型 |
|------|------|
| 多模态模型 | M²-Encoder-0.4B (768 维，中英双语) |
| 向量数据库 | Milvus Lite (嵌入式 SQLite) |
| Web 界面 | Gradio 4.x |
| 深度学习 | PyTorch 2.5 (CPU-only) |
| 平台 | Windows 10/11, Python 3.10 |

## 运行测试

```powershell
conda activate m2-encoder
cd D:\Best_TV\PicSeek

# 全量测试 (embedding 模块耗时长，单独跑)
python -m pytest tests/test_logger.py tests/test_milvus_client.py tests/test_indexer.py tests/test_webui.py tests/test_app.py -v

# 代码检查
ruff check config.py embedding/ database/ pipeline/ webui/ app.py utils/
mypy --ignore-missing-imports --follow-imports=skip config.py app.py utils/logger.py database/milvus_client.py pipeline/indexer.py webui/search_ui.py
```

---

## 待完善 / 改进 / 优化 (Roadmap)

### 功能增强
- [ ] **相似度阈值过滤**：当前返回所有 Top-K 结果，未过滤低相似度图片。建议加 `min_score` 滑块，低于阈值的结果自动隐藏
- [ ] **图片预览点击放大**：Gallery 结果点击后弹窗查看大图
- [ ] **入库进度持久化**：中断后重新扫描能从断点继续，而非重新向量化
- [ ] **支持子文件夹递归扫描**：当前仅扫描 `pics/` 一级目录，不支持 `pics/旅行/`, `pics/工作/` 等子目录
- [ ] **删除/管理已入库图片**：在素材管理 Tab 支持单张删除或清空图库
- [ ] **入库结果可视化**：入库后展示新增图片的缩略图网格，而非仅文字统计
- [ ] **多模态检索融合**：同时输入文字 + 参考图，加权融合两个查询向量

### 性能优化
- [ ] **入库时复用已有向量**：已入库图片在增量扫描时不应重复编码。当前按文件名去重可避免重复写入 Milvus，但 `scan_new_images` 仍会遍历全目录
- [ ] **模型常驻内存**：M2Embedding 已是单例，但 Gradio 热重载时可能重复加载。建议加进程锁或 `--reload` 保护
- [ ] **批量编码优化**：`encode_images_batch` 当前逐张编码，可改为 true batch inference 提升吞吐
- [ ] **图片尺寸预处理**：入库前统一 resize 到模型输入尺寸，避免 PIL 在推理时实时 resize 消耗 CPU
- [ ] **Milvus 索引调优**：当前 HNSW 参数 (M=16, efConstruction=200, ef=64) 适合万级图库。若规模扩大到十万级，需调大 `M` 和 `efConstruction`

### 工程健壮性
- [ ] **pkg_resources 兼容**：当前通过 shim 绕过 setuptools>=67 移除 `pkg_resources` 的问题。长期应升级 pytorch_lightning 或等待上游修复
- [ ] **Milvus Lite 文件锁**：测试中 TemporaryDirectory 清理时偶发 PermissionError（Windows 特有），生产环境不影响但测试不优雅
- [ ] **Gradio 后台线程日志干扰**：Gradio 的版本检查线程在 pytest teardown 后写日志报 I/O 错误，需 suppress
- [ ] **配置文件外置**：当前 `config.py` 所有参数硬编码，后续可支持 `config.yaml` 或环境变量覆盖
- [ ] **异常恢复**：入库中途崩溃后，已入库图片的 Milvus 数据可能不一致。建议加 WAL 或事务回滚语义

### 部署与运维
- [x] **Nginx 静态图片托管** (v1.1 已实现)
- [ ] **Docker 化**：提供 Dockerfile 一键部署，解决 conda 环境依赖问题
- [ ] **系统托盘 / 开机自启**：Windows 下最小化到托盘，开机自动启动后台服务
- [ ] **模型热切换**：支持切换 M²-Encoder-1B / 10B 等更大模型，提升检索精度（需 GPU）

### OCR 能力
- [ ] **OCR 字段启用**：Milvus schema 已预留 `ocr_text` 字段。配合 PaddleOCR / Tesseract，实现「搜图片里的文字」功能
- [ ] **OCR + 语义混合检索**：文字搜图时间时匹配 OCR 文本和语义向量，按权重融合排序

---

> **当前版本**: v1.1 | **测试**: 41 passed | **类型检查**: mypy 0 issues | **代码规范**: ruff 0 errors