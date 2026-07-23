"""PicSeek v2.1 — FastAPI microservice (Milvus edition)."""

from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    API_HOST,
    API_PORT,
    DEVICE,
    IMAGE_CACHE_DIR,
    MILVUS_DB_PATH,
)
from database.client import PicSeekDB
from database.dict import EntityDictionary
from embedding.m2_embedding import M2Embedding
from utils.logger import configure_logging

logger = logging.getLogger(__name__)


db: PicSeekDB
embedder: M2Embedding
entity_dict: EntityDictionary


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle: startup → yield → shutdown."""
    global db, embedder, entity_dict

    # ---- Startup ----
    logger.info("PicSeek v2.1 starting up...")

    # Database (Milvus Lite)
    db = PicSeekDB(MILVUS_DB_PATH)
    db.connect()
    logger.info("Milvus connected: %s", MILVUS_DB_PATH)

    # Embedding model
    logger.info("Loading M2-Encoder (CPU)...")
    embedder = M2Embedding(device=DEVICE)
    logger.info("M2-Encoder loaded")

    # Entity dictionary
    entity_dict = EntityDictionary()
    entity_dict.load(db)
    logger.info("EntityDictionary: %d names", entity_dict.total_count)

    # Image cache
    os.makedirs(IMAGE_CACHE_DIR, exist_ok=True)

    # Store in app.state
    app.state.db = db
    app.state.embedder = embedder
    app.state.entity_dict = entity_dict

    from api.router import create_router
    router = create_router(db, embedder, entity_dict, IMAGE_CACHE_DIR)
    app.include_router(router)
    logger.info("Router attached")

    yield

    # ---- Shutdown ----
    logger.info("PicSeek v2.1 shutting down...")
    db.close()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    configure_logging()

    app = FastAPI(
        title="PicSeek v2.1",
        description="Cross-modal image retrieval with hybrid search (vector + scalar + like), powered by Milvus",
        version="2.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host=API_HOST,
        port=API_PORT,
        log_level="info",
    )
