# app 模块任务（主入口）

- [x] 创建 `app.py`，作为项目唯一启动入口
- [x] 解析 CLI 参数：`--reset-db` 重建数据库，`--port` 指定端口（默认 7860）
- [x] 启动时初始化日志系统（调用 `configure_logging`）
- [x] 启动时加载 M2Embedding 模型（单例，全局复用）
- [x] 启动时连接 Milvus Lite 并创建 collection（若不存在）
- [x] `--reset-db` 时 drop collection 后重建
- [x] 构建 Gradio UI（调用 `build_ui`）
- [x] 调用 `demo.launch(server_name="0.0.0.0", server_port=port)`
- [x] 启动日志输出访问地址
- [x] 异常保护：模型加载失败 -> 退出前打印清晰错误信息
- [x] 自检：`python app.py --help` 输出参数说明
