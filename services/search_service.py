"""Search service: hybrid retrieval (vector + scalar + like) + prompt feedback."""

from __future__ import annotations

import asyncio
import time
from typing import Any, List

from database.client import PicSeekDB
from database.search import build_filter_expr, l2_to_cosine
from models.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
)


async def search_by_text(
    request: SearchRequest,
    db: PicSeekDB,
    embedder: Any,
) -> SearchResponse:
    """Execute hybrid text-to-image search.

    Flow: encode text → ANN 200 → scalar filter → fallback ANN 500 if needed.
    """
    t0 = time.perf_counter()

    # Step 1: encode query text
    query_vec = embedder.encode_text(request.query)
    vec_list: list[float] = query_vec.tolist() if hasattr(query_vec, "tolist") else list(query_vec)

    # Step 2: build filter expression
    filter_expr = ""
    if request.filters:
        filter_expr = build_filter_expr(
            company_id=request.filters.company_id,
            category=request.filters.category,
            world_forge_name_like=request.filters.world_forge_name_regex,
            keyword=request.filters.keyword,
        )
    else:
        # Even without explicit filters, still isolate by company_id
        filter_expr = ''  # no filters, search all (should not happen in production)

    # Step 3: ANN search (200 candidates) + scalar filter
    rows = await asyncio.to_thread(
        db.search,
        vector=vec_list,
        limit=request.top_k * 2,  # oversample for filtering
        filter_expr=filter_expr,
    )

    # Step 4: if not enough results, fallback ANN 500
    if len(rows) < request.top_k:
        fallback_rows = await asyncio.to_thread(
            db.search,
            vector=vec_list,
            limit=500,
            filter_expr=filter_expr,
        )
        rows = fallback_rows

    # Step 5: build results with L2→cosine conversion
    results: List[SearchResultItem] = []
    for row in rows[: request.top_k]:
        l2_dist = float(row.get("distance", 1.0))
        sim = l2_to_cosine(l2_dist)
        entity = row.get("entity", {})
        results.append(
            SearchResultItem(
                media_file_id=int(entity.get("media_file_id", 0)),
                http_path=str(entity.get("http_path", "")),
                world_forge_name=str(entity.get("world_forge_name", "")),
                category=str(entity.get("category", "")),
                forge_type=str(entity.get("forge_type", "")),
                description=str(entity.get("description", "")),
                tags=str(entity.get("tags", "")),
                create_by=str(entity.get("create_by", "")),
                company_id=str(entity.get("company_id", "")),
                similarity=round(sim, 4),
            )
        )

    elapsed = (time.perf_counter() - t0) * 1000.0

    # Get total indexed count
    total = await asyncio.to_thread(db.count)

    return SearchResponse(
        query=request.query,
        results=results,
        total_indexed=total,
        elapsed_ms=round(elapsed, 2),
    )


async def get_prompt_feedback(
    request: FeedbackRequest,
    db: PicSeekDB,
) -> FeedbackResponse:
    """Retrieve the prompt of a specific image for user refinement."""
    rows = await asyncio.to_thread(
        db.query,
        filter_expr=f"media_file_id == {request.media_file_id}",
        output_fields=["media_file_id", "http_path", "prompt", "world_forge_name", "tags"],
        limit=1,
    )

    if not rows:
        return FeedbackResponse(media_file_id=request.media_file_id)

    row = rows[0]
    return FeedbackResponse(
        media_file_id=int(row.get("media_file_id", 0)),
        http_path=str(row.get("http_path", "")),
        prompt=str(row.get("prompt", "")),
        world_forge_name=str(row.get("world_forge_name", "")),
        tags=str(row.get("tags", "")),
    )
