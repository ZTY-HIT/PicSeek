# PicSeek — 本地跨模态图文检索

基于 **M²-Encoder + Milvus Lite + Gradio** 的本地图片语义检索系统。输入文字描述或上传参考图，秒级返回本地图库中语义最相似的图片。纯 CPU 运行，所有数据不离开本机。

---

## v1.1 更新日志

- **Ctrl+C 优雅退出**：信号处理 + atexit 钩子，自动清理 Milvus Lite 和端口占用，不会再出现重启 localhost 失败的问题
- **Nginx 静态图片托管（可选）**：`nginx_manager.py` 管理 Nginx 生命周期，图片可通过 `http://localhost:8089/pic/xxx.jpg` 访问。未安装 Nginx 时自动降级为本地路径模式
- **新增 CLI 参数**：`--no-nginx`（禁用 Nginx）、`--nginx-port`（自定义端口）、`--install-nginx-guide`（显示安装指引）

---

## 本地使用指南

### 第一步：准备图片

把你想检索的图片放进 `pics/` 目录：

```
pics/
├── 海边日落.jpg
├── 赛博朋克城市.png
├── 可爱猫咪.webp
└── ...（随意放，支持 .jpg / .jpeg / .png / .webp / .bmp）
```

### 第二步：启动服务

```powershell
conda activate m2-encoder
cd D:\Best_TV\PicSeek
python app.py
```

首次启动会加载 M2-Encoder 模型（约 30-60 秒，仅此一次）。看到以下输出即启动成功：

```
==================================================
  PicSeek 已启动!
  Gradio : http://localhost:7860
  图库目录: pics/
  数据库  : D:\Best_TV\PicSeek\milvus_data\picseek.db
  按 Ctrl+C 优雅退出
==================================================
```

### 第三步：浏览器操作

打开 `http://localhost:7860`，你会看到三个 Tab：

#### Tab 1 — 文搜图
1. 在输入框输入文字描述（中文/英文均可），比如 `日落海滩`、`蓝色建筑`
2. 选择 Top-K（1/2/5/10）
3. 点「检索」或按回车
4. 结果按相似度降序展示，每张图下方标注相似度分数

#### Tab 2 — 图搜图
1. 拖拽或上传一张参考图片
2. 上传后自动检索，无需点击按钮
3. 结果展示与文搜图相同

#### Tab 3 — 素材管理
- 显示当前图库总数
- 点「🔄 扫描新图片并入库」将 `pics/` 中的新图片批量向量化并写入数据库
- 入库后即可在文搜图/图搜图中检索到

### 第四步：关闭

在终端按 `Ctrl+C`，程序会自动：
- 关闭 Milvus Lite 数据库连接
- 清理残留进程和端口占用
- 打印 "PicSeek 已关闭"

---

## CLI 参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--port` | Gradio Web 服务端口 | 7860 |
| `--reset-db` | 删除并重建向量数据库（图片需重新入库） | 关闭 |
| `--share` | 通过 Gradio 生成公网临时链接 | 关闭 |
| `--no-nginx` | 禁用 Nginx（只用本地路径） | 关闭 |
| `--nginx-port` | Nginx 端口 | 8089 |
| `--install-nginx-guide` | 显示 Nginx 安装指引 | — |

示例：

```powershell
# 重建数据库（换了批图片时用）
python app.py --reset-db

# 自定义端口
python app.py --port 8888

# 不用 Nginx
python app.py --no-nginx
```

---

## Nginx 静态图片托管（可选）

Nginx 让你的图片可以通过 `http://localhost:8089/pic/xxx.jpg` 直接访问，方便用其他工具或脚本读取。

### 安装 Nginx（一次性）

1. 下载 Windows 版 Nginx：http://nginx.org/en/download.html（推荐 stable 版，如 nginx-1.26.x）
2. 解压后，把这两个文件复制到 `nginx/` 目录：
   ```
   nginx/
   ├── nginx.exe        ← 从解压目录复制
   └── conf/
       ├── nginx.conf    ← 项目自带，无需动
       └── mime.types    ← 从解压目录的 conf/ 里复制
   ```
3. 重新启动 `python app.py`，Nginx 会自动启动

验证：浏览器打开 `http://localhost:8089/pic/` 应该能看到图片目录列表。

---

## 常见问题

**Q: Ctrl+C 后再启动报"端口被占用"？**
A: v1.1 已修复——启动时会自动检测端口并清理残留进程。如果仍然失败，重启电脑或手动 `taskkill /F /IM python.exe`。

**Q: 检索结果为空？**
A: 先去「素材管理」Tab 点「扫描新图片并入库」。只有入库后的图片才能被检索到。

**Q: 入库很慢？**
A: CPU 编码每张图片约 2-5 秒。100 张图大约需要 3-8 分钟。后续再次入库只处理新增图片（增量），不会重复编码。

**Q: 如何换一批图片？**
A: 清空 `pics/`，放入新图片，然后 `python app.py --reset-db`，再在素材管理 Tab 重新入库。

**Q: 图片放在子文件夹里能识别吗？**
A: v1.1 仅扫描 `pics/` 一级目录。子文件夹支持在 roadmap 中。

---

## 项目结构

```
PicSeek/
├── app.py                    # 主入口
├── config.py                 # 全局配置
├── nginx_manager.py          # Nginx 生命周期管理
├── embedding/                # M2-Encoder 向量化
├── database/                 # Milvus Lite 封装
├── pipeline/                 # 素材入库流程
├── webui/                    # Gradio 界面
├── utils/                    # 日志工具
├── nginx/                    # Nginx 配置
├── tests/                    # pytest 测试 (30 tests)
├── pics/                     # ★ 你的图片放这里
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
| 静态文件托管 | Nginx (可选) |
| 深度学习 | PyTorch 2.5 (CPU-only) |
| 平台 | Windows 10/11, Python 3.10 |

## 运行测试

```powershell
conda activate m2-encoder
cd D:\Best_TV\PicSeek

# 全量测试 (embedding 模块耗时长，单独跑)
python -m pytest tests/test_logger.py tests/test_milvus_client.py tests/test_indexer.py tests/test_webui.py tests/test_app.py -v

# 代码检查
ruff check config.py embedding/ database/ pipeline/ webui/ app.py utils/ nginx_manager.py
mypy --ignore-missing-imports --follow-imports=skip config.py app.py utils/logger.py database/milvus_client.py pipeline/indexer.py webui/search_ui.py nginx_manager.py
```

---

## 待完善 / 改进 / 优化 (Roadmap)

### 功能增强
- [ ] **相似度阈值过滤**：加 `min_score` 滑块，低于阈值的结果自动隐藏
- [ ] **图片预览点击放大**：Gallery 结果点击后弹窗查看大图
- [ ] **入库进度持久化**：中断后重新扫描能从断点继续
- [ ] **支持子文件夹递归扫描**：当前仅扫描 `pics/` 一级目录
- [ ] **删除/管理已入库图片**：在素材管理 Tab 支持单张删除或清空图库
- [ ] **入库结果可视化**：入库后展示新增图片的缩略图网格
- [ ] **多模态检索融合**：同时输入文字 + 参考图，加权融合查询向量

### 性能优化
- [ ] **入库时复用已有向量**：已入库图片在增量扫描时不应重复编码
- [ ] **模型常驻内存**：Gradio 热重载保护
- [ ] **批量编码优化**：改为 true batch inference
- [ ] **图片尺寸预处理**：入库前统一 resize
- [ ] **Milvus 索引调优**：十万级图库参数调整

### 工程健壮性
- [ ] **pkg_resources 兼容**：当前通过 shim 绕过，长期应升级 pytorch_lightning
- [ ] **Milvus Lite 文件锁**：测试 cleanup 偶发 PermissionError（Windows 特有）
- [ ] **配置文件外置**：支持 `config.yaml` 或环境变量覆盖
- [ ] **异常恢复**：入库中途崩溃的 WAL / 事务回滚

### 部署与运维
- [x] **Nginx 静态图片托管** (v1.1 已实现)
- [ ] **Docker 化**
- [ ] **系统托盘 / 开机自启**
- [ ] **模型热切换**：支持 M²-Encoder-1B / 10B（需 GPU）

### OCR 能力
- [ ] **OCR 字段启用**：Milvus schema 已预留 `ocr_text` 字段
- [ ] **OCR + 语义混合检索**

---

> **当前版本**: v1.1 | **测试**: 30 passed | **类型检查**: mypy 0 issues | **代码规范**: ruff 0 errors