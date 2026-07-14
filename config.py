import os

# ===== 项目根目录 =====
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ===== 模型路径 =====
ANTMMF_ROOT = os.path.join(PROJECT_ROOT, "Ant-Multi-Modal-Framework")
M2_ENCODER_DIR = os.path.join(ANTMMF_ROOT, "prj", "M2_Encoder")
MODEL_CONFIG_PATH = os.path.join(M2_ENCODER_DIR, "configs", "Encoder_0.4B.json")
MODEL_CACHE_DIR = os.path.join(PROJECT_ROOT, ".cache", "modelscope")
MODEL_SCOPE_CACHE = MODEL_CACHE_DIR

# ===== 图片素材 =====
IMAGE_DIR = os.path.join(PROJECT_ROOT, "pics")
SUPPORTED_FORMATS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# ===== Milvus Lite =====
MILVUS_DATA_DIR = os.path.join(PROJECT_ROOT, "milvus_data")
MILVUS_DB_FILE = os.path.join(MILVUS_DATA_DIR, "picseek.db")
COLLECTION_NAME = "picseek_images"

# ===== 模型推理 =====
DEVICE = "cpu"
EMBEDDING_DIM = 768
FLASH_ATTN = False
PRECISION = 32

# ===== 检索 =====
DEFAULT_TOP_K = 5
MAX_BATCH_SIZE = 32

# ===== 日志 =====
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
LOG_FILE = "picseek.log"
LOG_MAX_BYTES = 10 * 1024 * 1024
LOG_BACKUP_COUNT = 5