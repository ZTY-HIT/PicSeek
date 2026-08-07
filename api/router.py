"""FastAPI router for PicSeek v2.1 (Milvus edition).

All endpoints: /parse, /search/text, /search/feedback, /index, /stats, /health
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, HTTPException

from database.client import PicSeekDB
from models.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    IndexRequest,
    IndexResponse,
    ParseRequest,
    ParseResponse,
    SearchRequest,
    SearchResponse,
)
from services.index_service import index_image
from services.parse_service import parse_description
from services.search_service import get_prompt_feedback, search_by_text

logger = logging.getLogger(__name__)


def create_router(
    db: PicSeekDB,
    embedder: Any,
    entity_dict: Any,
    cache_dir: str,
) -> APIRouter:
    """Create and configure the FastAPI router with all endpoints.

    Dependencies (db, embedder, entity_dict) are captured via closure.
    """
    router = APIRouter(prefix="/api/v1", tags=["PicSeek"])

    # ---- Parse ----

    @router.post("/parse", response_model=ParseResponse)
    async def parse(request: ParseRequest) -> ParseResponse:
        """Parse user description and return suggested filters."""
        try:
            return await parse_description(
                description=request.description,
                category="场景",  # default, user hasn't selected yet
                entity_dict=entity_dict,
            )
        except Exception as e:
            logger.exception("Parse failed")
            raise HTTPException(status_code=500, detail=str(e))

    # ---- Search ----

    @router.post("/search/text", response_model=SearchResponse)
    async def search_text(request: SearchRequest) -> SearchResponse:
        """Hybrid text-to-image search (requires company_id in filters for multi-tenant isolation)."""
        if request.filters is None or not request.filters.company_id:
            raise HTTPException(status_code=400, detail="company_id is required in filters")
        try:
            return await search_by_text(request, db, embedder)
        except Exception as e:
            logger.exception("Search failed")
            raise HTTPException(status_code=500, detail=str(e))

    @router.post("/search/feedback", response_model=FeedbackResponse)
    async def search_feedback(request: FeedbackRequest) -> FeedbackResponse:
        """Get the prompt of an image for user refinement."""
        try:
            return await get_prompt_feedback(request, db)
        except Exception as e:
            logger.exception("Feedback failed")
            raise HTTPException(status_code=500, detail=str(e))

    # ---- Index ----

    @router.post("/index", response_model=IndexResponse)
    async def index(request: IndexRequest) -> IndexResponse:
        """Index a single image (download -> encode -> upsert)."""
        try:
            return await index_image(request, db, embedder, entity_dict, cache_dir)
        except Exception as e:
            logger.exception("Index failed")
            raise HTTPException(status_code=500, detail=str(e))

    # ---- Prompt ----

    @router.get("/prompt/{mid}")
    async def get_prompt(mid: int):
        """Return the prompt for a given media_file_id as a simple HTML page."""
        from fastapi.responses import HTMLResponse
        try:
            fb_req = FeedbackRequest(media_file_id=mid)
            fb_resp = await get_prompt_feedback(fb_req, db)
        except Exception as e:
            return HTMLResponse(
                "<h2>Error</h2><p>" + str(e) + "</p><p><a href='#' onclick='window.close()'>Close</a></p>"
            )
        p = fb_resp.prompt or "(no prompt stored)"
        n = fb_resp.world_forge_name or ""
        return HTMLResponse(
            '<!DOCTYPE html><html lang="zh"><head><meta charset="UTF-8">'
            '<title>Prompt #' + str(mid) + '</title>'
            '<style>body{font-family:Arial;max-width:800px;margin:30px auto;padding:20px}'
            'h2{color:#2563eb}.box{background:#fffbeb;border:1px solid #f59e0b;border-radius:8px;'
            'padding:18px;margin:12px 0}.prompt{font-size:15px;color:#333;white-space:pre-wrap;'
            'line-height:1.6}.meta{font-size:12px;color:#888;margin-top:10px}a{color:#2563eb}'
            '</style></head><body>'
            '<h2>Prompt for Image #' + str(mid) + '</h2>'
            '<div class="box"><div class="prompt">' + p + '</div></div>'
            '<div class="meta">Name: ' + n + ' | Path: ' + (fb_resp.http_path or '') + '</div>'
            "<p><a href='#' onclick='window.close()'>Close</a></p>"
            '</body></html>'
        )

    # ---- Stats ----

    @router.get("/stats")
    async def stats() -> dict:
        """Return database statistics."""
        try:
            total = await asyncio.to_thread(db.count)
            from database.search import CATEGORY_TO_FORGE_TYPES
            by_type = {}
            for ft_list in CATEGORY_TO_FORGE_TYPES.values():
                for ft in ft_list:
                    cnt = await asyncio.to_thread(
                        db.count, f'forge_type == "{ft}"'
                    )
                    by_type[ft] = cnt
            return {
                "total_rows": total,
                "indexed": total,  # all records with vector in Milvus
                "by_forge_type": by_type,
                "entity_count": entity_dict.total_count,
            }
        except Exception as e:
            logger.exception("Stats failed")
            raise HTTPException(status_code=500, detail=str(e))

    # ---- Health ----

    @router.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        """Health check endpoint."""
        db_ok = False
        try:
            await asyncio.to_thread(db.count)
            db_ok = True
        except Exception:
            pass

        model_ok = embedder is not None

        return HealthResponse(
            status="ok" if (db_ok and model_ok) else "degraded",
            db_connected=db_ok,
            model_loaded=model_ok,
            entity_count=entity_dict.total_count,
        )

    return router
