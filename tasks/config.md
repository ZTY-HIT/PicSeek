# config 模块任务

- [x] 定义 `PROJECT_ROOT`（`os.path.dirname(os.path.abspath(__file__))`）
- [x] 定义模型路径常量（`ANTMMF_ROOT`, `M2_ENCODER_DIR`, `MODEL_CONFIG_PATH`, `MODEL_CACHE_DIR`, `MODEL_SCOPE_CACHE`）
- [x] 定义图片素材路径常量（`IMAGE_DIR`, `SUPPORTED_FORMATS`）
- [x] 定义 Milvus Lite 路径常量（`MILVUS_DATA_DIR`, `MILVUS_DB_FILE`, `COLLECTION_NAME`）
- [x] 定义模型推理参数（`DEVICE="cpu"`, `EMBEDDING_DIM=768`, `FLASH_ATTN=False`, `PRECISION=32`）
- [x] 定义检索参数（`DEFAULT_TOP_K=20`, `MAX_BATCH_SIZE=32`）
- [x] 定义日志参数（`LOG_DIR`, `LOG_FILE`, `LOG_MAX_BYTES`, `LOG_BACKUP_COUNT`）
- [x] 自检：`python -c "import config; print(config.EMBEDDING_DIM)"` 能正常输出 768
