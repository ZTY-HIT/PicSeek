# PicSeek 总体进度

> 最后更新: 2026-07-13

## 模块完成状态

- [x] **config** — 全局配置常量 (8 子任务) → [tasks/config.md](tasks/config.md)
- [x] **utils** — 日志配置 Windows 适配 (4 子任务) → [tasks/utils.md](tasks/utils.md)
- [x] **embedding** — M2-Encoder 模型封装 (12 子任务) → [tasks/embedding.md](tasks/embedding.md)
- [x] **database** — Milvus Lite 客户端封装 (13 子任务) → [tasks/database.md](tasks/database.md)
- [x] **pipeline** — 素材入库流程 (13 子任务) → [tasks/pipeline.md](tasks/pipeline.md)
- [x] **webui** — Gradio 搜索界面 (14 子任务) → [tasks/webui.md](tasks/webui.md)
- [x] **app** — 主入口 & 启动编排 (11 子任务) → [tasks/app.md](tasks/app.md)

## 执行顺序

```
Phase 1: config ──┬── utils
                  │
Phase 2: embedding ── database
                  │
Phase 3: pipeline
                  │
Phase 4: webui
                  │
Phase 5: app (集成联调)
```

`config` 和 `utils` 可并行；`embedding` 和 `database` 可并行。

## 自检速查

| 阶段 | 自检命令 | 预期结果 |
|------|---------|---------|
| config | `python -c "import config; print(config.EMBEDDING_DIM)"` | `768` |
| utils | `python -c "from utils.logger import get_logger; get_logger('t').info('ok')"` | 日志输出 + 文件写入 |
| embedding | `python -c "from embedding.m2_embedding import M2Embedding; m=M2Embedding(); print(m.encode_text('test').shape)"` | `(768,)` |
| database | `python -c "from database.milvus_client import MilvusClientWrapper; c=MilvusClientWrapper(); print(c.get_count())"` | `0` |
| pipeline | 通过脚本调用 `index_all()` | 返回 `{"new": N, ...}` |
| webui | `python webui/search_ui.py` | 无 import 报错 |
| app | `python app.py --help` | 参数说明输出 |
