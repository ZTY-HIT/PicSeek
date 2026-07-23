"""Indexing service: download image → encode → upsert DB."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from database.client import PicSeekDB
from database.dict import EntityDictionary
from models.schemas import IndexRequest, IndexResponse

logger = logging.getLogger(__name__)


async def index_image(
    request: IndexRequest,
    db: PicSeekDB,
    embedder: Any,
    entity_dict: EntityDictionary,
    cache_dir: str,
) -> IndexResponse:
    """Index a single image into the vector database.

    Steps: download → encode → upsert → update dictionary.
    """
    t0 = time.perf_counter()

    # Step 1: ensure local cache
    from services.cache_service import ensure_cached
    local_path = await ensure_cached(request.http_path, cache_dir)

    # Step 2: encode image
    from PIL import Image
    img = Image.open(local_path).convert("RGB")
    vec = embedder.encode_image(img)
    vec_list: list[float] = vec.tolist() if hasattr(vec, "tolist") else list(vec)

    # Step 3: upsert to Milvus
    file_name = request.http_path.rsplit("/", 1)[-1] if "/" in request.http_path else request.http_path
    data = {
        "media_file_id": request.media_file_id,
        "file_name": file_name,
        "http_path": request.http_path,
        "world_forge_name": request.world_forge_name,
        "forge_type": request.forge_type,
        "category": request.category,
        "tags": request.tags or "",
        "description": request.description or "",
        "prompt": "",  # populated by CSV import, not indexing
        "pic_vec": vec_list,
        "indexed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    await asyncio.to_thread(db.upsert_by_media_id, request.media_file_id, data)

    # Step 4: update in-memory entity dictionary
    entity_dict.add(request.world_forge_name, request.forge_type, request.category)

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "Indexed media_file_id=%d name=%s in %.0fms",
        request.media_file_id,
        request.world_forge_name,
        elapsed,
    )

    return IndexResponse(
        media_file_id=request.media_file_id,
        status="indexed",
        indexed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
