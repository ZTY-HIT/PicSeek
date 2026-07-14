# database 模块任务

- [x] 创建 `database/__init__.py`
- [x] 创建 `database/milvus_client.py`，定义 `MilvusClientWrapper` 类
- [x] `__init__` 中使用 `MilvusClient(uri=config.MILVUS_DB_FILE)` 连接 Milvus Lite
- [x] 实现 `create_collection()`：建 collection，字段 id(INT64自增)/filename(VARCHAR512)/pic_vec(FLOAT_VECTOR768)/ocr_text(VARCHAR2048)/file_size(INT64)/created_at(INT64)
- [x] `create_collection()` 幂等：已存在则跳过，不报错
- [x] 实现 `create_index()`：HNSW, metric_type=IP, M=16, efConstruction=200
- [x] 实现 `insert(records)`：批量插入 `[{filename, pic_vec, ocr_text, file_size, created_at}]`
- [x] 实现 `search(query_vec, top_k)`：返回 `[{filename, distance}]` 列表
- [x] 实现 `get_all_filenames()`：返回已入库的所有 filename 集合（用于去重）
- [x] 实现 `get_count()`：返回库内总图片数
- [x] 实现 `drop_collection()`：用于 `--reset-db`
- [x] 实现 `close()`：断开连接
- [x] 自检：`python -c "from database.milvus_client import MilvusClientWrapper; c = MilvusClientWrapper(); c.create_collection(); print(c.get_count())"` 输出 0
