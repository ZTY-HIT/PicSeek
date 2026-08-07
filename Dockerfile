FROM nvidia/cuda:11.8.0-base-ubuntu22.04

# Proxy settings for apt/pip during build
ARG http_proxy
ARG https_proxy
ENV http_proxy=$http_proxy
ENV https_proxy=$https_proxy

# Remove 'universe' from apt sources (blocked by company proxy)
# Then install available system packages without universe
RUN sed -i '/universe/d' /etc/apt/sources.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 \
    wget ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1

# Install pip via bootstrap script (python3-pip is in universe)
RUN wget -q https://bootstrap.pypa.io/get-pip.py && \
    python get-pip.py --no-cache-dir && \
    rm get-pip.py

WORKDIR /app

# Install PyTorch with CUDA 11.8 support
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118

# Install remaining dependencies
COPY requirements.txt .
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

# Ensure volume mount points exist
RUN mkdir -p /app/milvus_data /app/.cache /app/logs

EXPOSE 8080

ENV MILVUS_DB_PATH=/app/milvus_data/picseek.db
ENV IMAGE_CACHE_DIR=/app/.cache/images
ENV MODEL_CACHE_DIR=/app/.cache/modelscope
ENV API_HOST=0.0.0.0
ENV API_PORT=8080

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--log-level", "info"]