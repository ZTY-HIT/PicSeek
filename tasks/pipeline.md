# pipeline 模块任务

- [x] 创建 `pipeline/__init__.py`
- [x] 创建 `pipeline/indexer.py`，定义 `ImageIndexer` 类
- [x] `__init__` 接收 `embedding_model` 和 `milvus_client` 两个依赖
- [x] 实现 `scan_new_images()`：glob `IMAGE_DIR` 下所有 `SUPPORTED_FORMATS` 文件，过滤已入库（调用 `milvus_client.get_all_filenames()` 取差集）
- [x] 实现 `index_image(img_path)`：单张图片 打开->转RGB->编码->归一化->返回 record dict
- [x] 实现 `index_all(progress_callback=None)`：批量入库入口
- [x] `index_all` 中分批处理（batch_size=config.MAX_BATCH_SIZE）
- [x] `index_all` 中每批调用 `milvus_client.insert(batch_records)`
- [x] `index_all` 支持 `progress_callback(added, total)` 回传进度
- [x] `index_all` 返回统计 `{"new": N, "skipped": M, "errors": E}`
- [x] 异常处理：单张图片损坏 -> WARNING 日志 + 跳过，不中断整批
- [x] 入库完成后确保索引已创建（调用 `create_index`）
- [x] 自检：`python -c "from pipeline.indexer import ImageIndexer; ..."` 能在 pics/ 有图片时成功入库
