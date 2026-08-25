# PicSeek

**Cross-modal image retrieval for AIGC short-drama production.**

PicSeek lets creators search a large asset library using natural language, and
retrieves the most relevant images by combining semantic vector search with
precise scalar filtering. The goal is simple: **reuse existing images instead of
regenerating them**, cutting AI generation cost — and when nothing matches, fall
back to prompt refinement.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.5-orange" alt="PyTorch">
  <img src="https://img.shields.io/badge/FastAPI-0.139-teal" alt="FastAPI">
  <img src="https://img.shields.io/badge/Milvus-Lite-green" alt="Milvus">
  <img src="https://img.shields.io/badge/License-MIT-lightgrey" alt="License">
</p>

---

## Why PicSeek?

AIGC short-drama production generates thousands of images — characters, scenes,
props. Many newly requested images are semantically similar to ones that already
exist. Regenerating them wastes GPU time and money.

PicSeek solves this by:

1. **Indexing** every image into a shared text-image embedding space (768-dim).
2. **Parsing** a creator's description into structured filters (type + entity).
3. **Retrieving** with a hybrid strategy: vector ANN + scalar filter + fuzzy text.
4. **Closing the loop** by returning the matched image's original generation
   prompt, so the creator can tweak and regenerate only when needed.

---

## How It Works

A single search request drives a four-stage pipeline:

```
creator: "Xiao Yan's noodle shop, he is cooking noodles, steam rising"
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 1 · Type selection (hardcoded)                        │
│  scene / character / prop  →  maps to forge_type            │
│  e.g. scene → forge_type IN ('location','scene')            │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 2 · Context-aware entity extraction (dynamic)         │
│  match known entity names, then expand backwards to         │
│  punctuation/sentence start                                  │
│  "noodle shop" → "Xiao Yan's noodle shop"                    │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 3 · Hybrid retrieval                                   │
│  ① vector ANN (M2-Encoder 768-dim)                          │
│  ② scalar filter (forge_type + entity fuzzy match)          │
│  ③ keyword match on tags + description                      │
│  ANN 200 → filters → Top-k                                   │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
              satisfied ────┴──── not satisfied
                  │                   │
                reuse                ▼
                          Step 4 · Prompt feedback loop
                          return original prompt → tweak → regenerate
```

### Step 2 detail — why context matters

Bare-name matching loses important modifiers. PicSeek expands matches backwards
to keep the surrounding qualifiers:

| Input | Bare match | With context |
|-------|-----------|--------------|
| "Xiao Yan's noodle shop, he is cooking" | `noodle shop` | `Xiao Yan's noodle shop` |
| "Lin Ke'er draws her sword" | `sword` | `Lin Ke'er's sword` |
| "Wang Qiang, working hard, sweating" | `Wang Qiang` | `Wang Qiang, working hard` |

This keeps the filter precise while still matching via fuzzy search — `"noodle
shop"` also hits `"old street noodle shop"`.

### Step 3 detail — three dimensions at once

| Dimension | Input | Target | Method |
|-----------|-------|--------|--------|
| Vector semantic | full description | `vector` | HNSW ANN (L2) |
| Scalar exact | type + extracted entity | `forge_type`, `world_forge_name` | exact + fuzzy |
| Full-text | keywords from description | `tags`, `description` | substring match |

Keywords are extracted automatically from the description (length ≥ 2), so the
description itself drives the full-text dimension — no separate input box needed.

---

## Features

- **Unified cross-modal embedding** — M2-Encoder 0.4B maps text and images into
  the same 768-dim L2-normalized space.
- **Hybrid search** — vector ANN → scalar filter → fuzzy entity match, ordered
  for precision over brute-force recall.
- **Multi-tenant isolation** — every query requires a `company_id`, enforced in
  the filter expression.
- **Query understanding** — category classification plus context-aware entity
  extraction from free-form text.
- **Prompt feedback loop** — fetch the original generation prompt of any result
  image for one-click refinement.
- **GPU / CPU fallback** — auto-detects CUDA; runs on CPU otherwise.
- **Docker-ready** — single-container deployment with GPU passthrough.

---

## Architecture

```
                 ┌──────────────────────────────────────┐
                 │         FastAPI app (app.py)         │
                 │  parse / search / index / health / UI│
                 └───────────────────┬──────────────────┘
                                     │
        ┌────────────────────────────┼─────────────────────────────┐
        ▼                            ▼                             ▼
  services/parse               services/search               services/index
  entity extraction            hybrid retrieval             image indexing
        │                            │                             │
        └─────────────┬──────────────┴──────────────┬──────────────┘
                      ▼                             ▼
            database/dict.py                database/client.py
            in-memory entity                Milvus Lite wrapper
            dictionary
                      │                             │
                      ▼                             ▼
          embedding/m2_embedding.py          Milvus Lite (embedded)
          M2-Encoder 768-dim                 local file storage
```

The service is stateless: the vector database lives on disk via Milvus Lite, and
the entity dictionary is rebuilt in memory at startup from distinct entities.

---

## Project Structure

```
PicSeek/
├── app.py                     # FastAPI app + server-rendered search UI
├── config.py                  # global configuration
├── models/schemas.py          # Pydantic request/response models
├── api/router.py              # REST endpoints
├── database/
│   ├── client.py              # Milvus Lite client wrapper (collection + index)
│   ├── dict.py                # in-memory entity dictionary
│   └── search.py              # filter-expression builder + similarity utils
├── embedding/m2_embedding.py  # M2-Encoder wrapper (encode_text / encode_image)
├── services/
│   ├── parse_service.py       # entity extraction with context expansion
│   ├── search_service.py      # hybrid retrieval orchestration
│   ├── index_service.py       # single-image indexing
│   └── cache_service.py       # MD5-keyed image caching
├── scripts/import_csv.py      # one-time batch import from CSV
├── tests/                     # pytest unit tests
├── Dockerfile / docker-compose.yml
├── environment.yml / requirements.txt
└── Ant-Multi-Modal-Framework/ # M2-Encoder model definition (vendored)
```

---

## Quick Start

### Prerequisites

- Python 3.10
- Docker (optional, for containerized deployment)
- A CUDA-capable GPU is optional — CPU fallback is supported

### 1. Set up the environment

```bash
conda env create -f environment.yml
conda activate m2-encoder
pip install -r requirements.txt
```

### 2. Prepare data

Create a `media_pics.csv` with at least these columns:

| column | description |
|--------|-------------|
| `media_file_id` | unique integer id |
| `http_path` | image URL (or local path) |
| `world_forge_name` | entity name |
| `forge_type` | `location` / `scene` / `character` / `prop` |
| `category` | scene / character / prop |
| `description` | rich textual description |
| `prompt` | the original generation prompt |
| `company_id` | tenant id for isolation |

Then import:

```bash
python scripts/import_csv.py
```

### 3. Run the service

```bash
uvicorn app:app --host 0.0.0.0 --port 8080
```

Open the search UI at `http://localhost:8080/`, or use the API directly.

### Docker deployment

```bash
docker build -t picseek:v2.1 .
docker-compose up -d
curl http://localhost:8080/api/v1/health
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/parse` | Parse a description → suggested filters |
| POST | `/api/v1/search/text` | Hybrid text-to-image search |
| POST | `/api/v1/search/feedback` | Get an image's original prompt |
| POST | `/api/v1/index` | Index a single image |
| GET  | `/api/v1/stats` | Database statistics |
| GET  | `/api/v1/health` | Health check |
| GET  | `/image-proxy` | Proxy an image URL for browser display |

### Search example

```bash
curl -X POST http://localhost:8080/api/v1/search/text \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Xiao Yan's noodle shop, he is cooking noodles",
    "top_k": 10,
    "filters": {
      "company_id": "1",
      "category": "scene",
      "world_forge_name_regex": "noodle shop"
    }
  }'
```

Response:

```json
{
  "query": "Xiao Yan's noodle shop, he is cooking noodles",
  "results": [
    {
      "media_file_id": 31978,
      "http_path": "http://.../image.png",
      "world_forge_name": "noodle shop",
      "category": "scene",
      "description": "noodle shop, interior, steam rising",
      "tags": "main view",
      "similarity": 0.8213
    }
  ],
  "total_indexed": 2300,
  "elapsed_ms": 341.5
}
```

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Milvus Lite** (embedded) | zero external service, local file storage, easy deploy |
| **Vector → scalar ordering** | ANN first for speed, scalar filter for precision |
| **Context-aware entity extraction** | keeps modifiers ("Xiao Yan's noodle shop") for accuracy |
| **Dynamic fields** | avoids schema migration when CSV columns change |
| **Sync client + `asyncio.to_thread`** | FastAPI async without blocking the event loop |
| **L2 → cosine conversion** | Milvus L2 distance normalized to [0,1] similarity |

---

## Tech Stack

| Component | Choice |
|-----------|--------|
| Multimodal model | M2-Encoder 0.4B (768-dim) |
| Vector database | Milvus Lite |
| API framework | FastAPI |
| UI | Gradio + server-rendered HTML |
| Deep learning | PyTorch (CUDA / CPU) |
| Deployment | Docker + docker-compose |

---

## License

[MIT](LICENSE)