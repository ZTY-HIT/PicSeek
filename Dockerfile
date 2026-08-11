FROM nvidia/cuda:11.8.0-base-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev python3-pip \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 \
    && python -m pip install --upgrade pip

# ---------- pip mirror (Tsinghua, fast for China) ----------
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple && \
    pip config set global.trusted-host pypi.tuna.tsinghua.edu.cn

WORKDIR /app

# PyTorch CUDA wheels - only available from official index (expect ~2GB, ~10-20 min)
RUN pip install --no-cache-dir torch==2.5.1 torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu118 \
    --trusted-host download.pytorch.org

# Remaining 170+ packages from Tsinghua (fast)
COPY requirements_docker.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY config.py .
COPY app.py .
COPY run_server.sh .
COPY embedding/ embedding/
COPY database/ database/
COPY services/ services/
COPY api/ api/
COPY models/ models/
COPY utils/ utils/
COPY scripts/ scripts/
COPY Ant-Multi-Modal-Framework/ Ant-Multi-Modal-Framework/

RUN mkdir -p /app/milvus_data /app/.cache /app/logs

EXPOSE 8080

ENV MILVUS_DB_PATH=/app/milvus_data/picseek.db
ENV IMAGE_CACHE_DIR=/app/.cache/images
ENV MODEL_CACHE_DIR=/app/.cache/modelscope

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--log-level", "info"]