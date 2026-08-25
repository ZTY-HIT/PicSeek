# PicSeek

Cross-modal image retrieval microservice with hybrid vector + scalar search.

PicSeek turns natural language into semantic embeddings and retrieves the most
relevant images from a large asset library — combining ANN vector search with
precise scalar filtering for accurate, multi-tenant-safe retrieval.

## Features

- **Cross-modal embedding**: M2-Encoder (768-dim) maps text queries and images into a shared semantic space
- **Hybrid search**: vector ANN → scalar filter → fuzzy entity match, ordered for precision
- **Multi-tenant isolation**: mandatory `company_id` filtering on every query
- **Query understanding**: category classification + context-aware entity extraction
- **Prompt feedback loop**: retrieve the original generation prompt of any result image for refinement
- **Production ready**: FastAPI + Milvus Lite + Gradio UI + Docker + GPU/CPU fallback

## Architecture

```
                    ┌─────────────────────────────────────┐
                    │           FastAPI (app.py)          │
                    │ /parse /search /index /health /ui   │
                    └────────────────┬────────────────────┘
                                     │
        ┌────────────────────────────┼────────────────────────────┐
        ▼                            ▼                            ▼
  services/parse              services/search              services/index
  (entity extraction)        (hybrid retrieval)          (image indexing)
        │                            │                            │
        └─────────────┬──────────────┴──────────────┬─────────────┘
                      ▼                             ▼
            database/dict.py                database/client.py
            (in-memory entities)            (Milvus Lite wrapper)
                      │                             │
                      ▼                             ▼
          embedding/m2_embedding.py          Milvus Lite (embedded)
          (M2-Encoder 768-dim)
```

## Quick Start

### Docker (recommended)

```bash
docker build -t picseek:v2.1 .
docker-compose up -d
curl http://localhost:8080/api/v1/health
```

### Local

```bash
conda env create -f environment.yml
conda activate m2-encoder
pip install -r requirements.txt
python scripts/import_csv.py     # one-time data import
uvicorn app:app --host 0.0.0.0 --port 8080
```

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/parse` | Parse description → suggested filters |
| POST | `/api/v1/search/text` | Hybrid text-to-image search |
| POST | `/api/v1/search/feedback` | Get an image's original prompt |
| POST | `/api/v1/index` | Index a single image |
| GET  | `/api/v1/stats` | Database statistics |
| GET  | `/api/v1/health` | Health check |

## Tech Stack

| Component | Choice |
|-----------|--------|
| Multimodal model | M2-Encoder 0.4B (768-dim) |
| Vector DB | Milvus Lite (embedded) |
| API | FastAPI |
| UI | Gradio + server-rendered HTML |
| Inference | PyTorch (CUDA / CPU) |
| Deploy | Docker + docker-compose |

## License

MIT