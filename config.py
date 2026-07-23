"""PicSeek v2.1 — global configuration (Milvus edition)."""

import os

# ===== Project root =====
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ===== Model paths =====
ANTMMF_ROOT = os.path.join(PROJECT_ROOT, "Ant-Multi-Modal-Framework")
M2_ENCODER_DIR = os.path.join(ANTMMF_ROOT, "prj", "M2_Encoder")
MODEL_CONFIG_PATH = os.path.join(M2_ENCODER_DIR, "configs", "Encoder_0.4B.json")
MODEL_CACHE_DIR = os.path.join(PROJECT_ROOT, ".cache", "modelscope")
MODEL_SCOPE_CACHE = MODEL_CACHE_DIR

# ===== Model inference =====
import torch as _torch; DEVICE = "cuda" if _torch.cuda.is_available() else "cpu"
EMBEDDING_DIM = 768
FLASH_ATTN = False
PRECISION = 32
MAX_BATCH_SIZE = 32

# ===== Milvus Lite =====
MILVUS_DB_PATH = os.path.join(PROJECT_ROOT, "milvus_data", "picseek.db")

# ===== Search =====
DEFAULT_TOP_K = 10
ANN_CANDIDATE_LIMIT = 200
ANN_FALLBACK_LIMIT = 500

# ===== API service =====
API_HOST = "0.0.0.0"
API_PORT = 8080

# ===== Image cache =====
IMAGE_CACHE_DIR = os.path.join(PROJECT_ROOT, ".cache", "images")

# ===== Logging =====
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
LOG_FILE = "picseek.log"
LOG_MAX_BYTES = 10 * 1024 * 1024
LOG_BACKUP_COUNT = 5
