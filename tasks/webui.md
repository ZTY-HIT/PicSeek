# webui 模块任务

- [x] 创建 `webui/__init__.py`
- [x] 创建 `webui/search_ui.py`，定义 `build_ui(embedding_model, milvus_client)` 函数
- [x] 实现 `search_by_text(query, top_k)`：文本编码 -> 向量检索 -> 组装 Gallery 结果
- [x] 实现 `search_by_image(pil_image, top_k)`：图片编码 -> 向量检索 -> 组装 Gallery 结果
- [x] 实现 `get_library_stats()`：返回 `"当前图库: X 张图片"`
- [x] 实现 `do_index_images(progress=gr.Progress)`：调用 `indexer.index_all` 并更新进度条
- [x] Gallery 结果格式：`[(abs_path, f"相似度: {dist:.4f}"), ...]`
- [x] 检索时空库处理：返回空列表 + 显示 "图库暂无图片，请先在 [素材管理] 中入库"
- [x] 创建 "文搜图" Tab：Textbox(输入) + Dropdown(Top-K) + Button(检索) + Gallery(结果)
- [x] 创建 "图搜图" Tab：Image(上传) + Dropdown(Top-K) + Gallery(结果)
- [x] 创建 "素材管理" Tab：Markdown(图库统计) + Button(扫描入库) + Progress
- [x] 创建 `gr.TabbedInterface` 聚合三个 Tab
- [x] 界面标题设为 "PicSeek - 本地图文检索"
- [x] 自检：`python webui/search_ui.py` 能无报错导入（不启动，仅 import 检查）
