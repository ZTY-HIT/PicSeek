"""PicSeek v2.1 -- FastAPI microservice with embedded search UI (Milvus edition)."""

from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response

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
    global db, embedder, entity_dict

    logger.info("PicSeek v2.1 starting up...")

    db = PicSeekDB(MILVUS_DB_PATH)
    db.connect()
    logger.info("Milvus connected: %s", MILVUS_DB_PATH)

    logger.info("Loading M2-Encoder (%s)...", DEVICE)
    embedder = M2Embedding(device=DEVICE)
    logger.info("M2-Encoder loaded")

    entity_dict = EntityDictionary()
    entity_dict.load(db)
    logger.info("EntityDictionary: %d names", entity_dict.total_count)

    os.makedirs(IMAGE_CACHE_DIR, exist_ok=True)

    app.state.db = db
    app.state.embedder = embedder
    app.state.entity_dict = entity_dict

    from api.router import create_router
    router = create_router(db, embedder, entity_dict, IMAGE_CACHE_DIR)
    app.include_router(router)
    logger.info("Router attached")

    yield

    logger.info("PicSeek v2.1 shutting down...")
    db.close()


def create_app() -> FastAPI:
    configure_logging()
    app = FastAPI(
        title="PicSeek v2.1",
        description="Cross-modal image retrieval with hybrid search",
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
# ---- Simple prompt page ----


# ============================================================
# Image proxy -- download intranet images for browser display
# ============================================================

@app.get("/image-proxy")
async def image_proxy(url: str = ""):
    """Proxy: download intranet image -> return JPEG to browser."""
    import httpx
    from services.cache_service import cache_path as get_cache_path

    if not url:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="url required")

    try:
        local_path = get_cache_path(url, IMAGE_CACHE_DIR)
        if not os.path.isfile(local_path):
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(60.0, connect=15.0),
                follow_redirects=True,
                trust_env=False,
            ) as client:
                resp = await client.get(url)
                resp.raise_for_status()
            with open(local_path, "wb") as f:
                f.write(resp.content)

        # Serve the cached file directly (full resolution)
        with open(local_path, "rb") as f:
            img_bytes = f.read()
        # Detect content type from extension
        ext = os.path.splitext(local_path)[1].lower()
        mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}.get(ext, "image/jpeg")
        return Response(content=img_bytes, media_type=mime)
    except Exception as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail=str(e))


# ============================================================
# Search UI (server-rendered, HTML entities for Chinese)
# ============================================================

# HTML entity references:
# &#x573a;&#x666f; = &#x573a;&#x666f; (scene)
# &#x89d2;&#x8272; = &#x89d2;&#x8272; (character)
# &#x9053;&#x5177; = &#x9053;&#x5177; (prop)

SEARCH_FORM = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<title>PicSeek v2.1</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f5f7fa;color:#333;min-height:100vh}}
.header{{background:linear-gradient(135deg,#1a1a2e,#16213e);color:#fff;padding:18px 28px;text-align:center}}
.header h1{{font-size:20px;font-weight:600}}
.header p{{font-size:12px;color:#8892b0;margin-top:3px}}
.container{{max-width:960px;margin:0 auto;padding:18px}}
.form-box{{background:#fff;border-radius:10px;padding:16px;box-shadow:0 1px 4px rgba(0,0,0,.08);margin-bottom:16px}}
.form-row{{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px;align-items:center}}
.form-row input,.form-row select{{padding:7px 10px;border:1px solid #ddd;border-radius:6px;font-size:13px}}
.form-row input[type=text]{{flex:1;min-width:100px}}
.form-row button{{padding:8px 20px;background:#2563eb;color:#fff;border:none;border-radius:6px;font-size:14px;cursor:pointer;font-weight:500}}
.form-row button:hover{{background:#1d4ed8}}
.summary{{font-size:13px;color:#666;margin-bottom:10px}}
.card{{background:#fff;border-radius:8px;padding:12px;margin-bottom:8px;display:flex;gap:12px;box-shadow:0 1px 3px rgba(0,0,0,.06);align-items:flex-start}}
.card img{{border-radius:6px;max-width:100%;max-height:300px;object-fit:contain;flex-shrink:0}}
.card .no-img{{width:280px;height:200px;background:#eee;display:flex;align-items:center;justify-content:center;color:#999;border-radius:6px;flex-shrink:0;font-size:12px}}
.card .info{{flex:1;min-width:0}}
.card .name{{font-size:14px;font-weight:600;margin-bottom:3px}}
.card .score{{color:#059669;font-weight:700;margin-left:5px}}
.card .meta{{font-size:11px;color:#888;margin-bottom:3px}}
.card .desc{{font-size:12px;color:#555;line-height:1.4;margin-bottom:3px}}
.card .tags{{font-size:10px;color:#aaa}}
.empty{{text-align:center;padding:30px;color:#999;font-size:14px}}
.links{{text-align:center;margin-top:14px;font-size:12px;color:#888}}
.links a{{color:#2563eb;text-decoration:none;margin:0 5px}}
label{{font-size:12px;color:#666;white-space:nowrap}}
</style>
</head>
<body>
<div class="header">
  <h1>PicSeek v2.1</h1>
  <p>Cross-modal Image Retrieval &mdash; Text to Image Search</p>
</div>
<div class="container">
  <div class="form-box">
    <form method="get" action="/">
      <div class="form-row">
        <label>Company ID:</label>
        <input type="text" name="company_id" value="{company_id}" style="width:80px">
        <label>Category:</label>
        <select name="category">
          {cat_options}
        </select>
        <label>Entity:</label>
        <input type="text" name="entity" value="{entity}" placeholder="optional fuzzy match" style="width:160px">
        <label>Top-K:</label>
        <select name="top_k">
          {tk_options}
        </select>
      </div>
      <div class="form-row">
        <input type="text" name="q" value="{q}" placeholder="Describe what you are looking for..." style="font-size:15px;padding:10px 14px">
        <button type="submit">Search</button>
      </div>
    </form>
  </div>
  {prompt}
  {results}
  <div class="links">
    <a href="/docs">API Docs</a> |
    <a href="/api/v1/health">Health</a> |
    <a href="/api/v1/stats">Stats</a>
  </div>
</div></body>
</html>"""


def _sel(current: str, target: str) -> str:
    return "selected" if current == target else ""


@app.get("/", response_class=HTMLResponse)
async def search_ui(
    q: str = "",
    company_id: str = "1",
    category: str = "",
    entity: str = "",
    top_k: int = 10,
    prompt_id: int = 0,
):
    """Server-rendered search page. No JavaScript needed."""
    # Map HTML entity form values to actual Chinese for filtering
    ENTITY_TO_CN_LOCAL = {
        "&#x573a;&#x666f;": "场景",
        "&#x89d2;&#x8272;": "角色",
        "&#x9053;&#x5177;": "道具",
    }
    cn_category = ENTITY_TO_CN_LOCAL.get(category, category)

    prompt_html = ""
    if prompt_id > 0:
        try:
            from services.search_service import get_prompt_feedback
            from models.schemas import FeedbackRequest
            fb_req = FeedbackRequest(media_file_id=prompt_id)
            fb_resp = await get_prompt_feedback(fb_req, db)
            if fb_resp.prompt:
                prompt_html = (
                    '<div style="background:#fffbeb;border:1px solid #f59e0b;border-radius:8px;padding:18px;margin-bottom:16px">'
                    '<h2 style="color:#d97706;margin:0 0 8px 0;font-size:16px">Prompt for Image #' + str(prompt_id) + '</h2>'
                    '<p style="color:#333;font-size:15px;white-space:pre-wrap;line-height:1.6;margin:0">' + fb_resp.prompt + '</p>'
                    '<div style="margin-top:10px;font-size:12px;color:#888">world_forge_name: ' + (fb_resp.world_forge_name or "") + '</div>'
                    '</div>'
                )
            else:
                prompt_html = (
                    '<div style="background:#fef2f2;border:1px solid #ef4444;border-radius:8px;padding:18px;margin-bottom:16px">'
                    '<h2 style="color:#dc2626;margin:0 0 8px 0;font-size:16px">No prompt for Image #' + str(prompt_id) + '</h2>'
                    '<p style="color:#666;margin:0">This image does not have a stored prompt.</p>'
                    '</div>'
                )
        except Exception as e:
            prompt_html = (
                '<div style="background:#fef2f2;border:1px solid #ef4444;border-radius:8px;padding:14px;margin-bottom:16px">'
                '<strong style="color:#dc2626">Error fetching prompt: ' + str(e) + '</strong>'
                '</div>'
            )

    if prompt_id > 0 and not q.strip():
        results_html = '<div class="empty"><a href="/">Back to search</a></div>'
    elif not q.strip():
        results_html = '<div class="empty">Enter a query and click Search</div>'


    if q.strip():
        logger.info(
            "Search: q=%s company=%s category=%s entity=%s top_k=%d",
            q, company_id, category, entity, top_k,
        )
        try:
            from models.schemas import SearchRequest, SearchFilters
            from services.search_service import search_by_text

            filters_dict: dict = {"company_id": company_id.strip() or "1"}
            if category and category not in ("", "?", "??"):
                filters_dict["category"] = cn_category
            if entity.strip():
                filters_dict["world_forge_name_regex"] = entity.strip()

            request = SearchRequest(
                query=q.strip(),
                top_k=min(top_k, 20),
                filters=SearchFilters(**filters_dict),
            )
            response = await search_by_text(request, db, embedder)
            logger.info("Search: %d results in %.0fms", len(response.results), response.elapsed_ms)

            if not response.results:
                results_html = (
                    f'<div class="empty">No results found '
                    f'({response.total_indexed} images, {response.elapsed_ms:.0f}ms)</div>'
                )
            else:
                parts = [
                    f'<div class="summary"><strong>{len(response.results)}</strong> results '
                    f'from {response.total_indexed} images ({response.elapsed_ms:.0f}ms)</div>'
                ]
                for item in response.results:
                    sim_pct = f"{item.similarity * 100:.1f}%"
                    name = item.world_forge_name or "(unnamed)"
                    cat = item.category or ""
                    ft = item.forge_type or ""
                    desc = (item.description or "")[:200]
                    tags = item.tags or "-"
                    parts.append(
                        "<div class=\"card\">"
                        "<img src=\"/image-proxy?url=" + item.http_path + "\" "
                        "onerror=\"this.style.display='none';this.nextElementSibling.style.display='flex'\" loading=\"lazy\">"
                        "<div class=\"no-img\" style=\"display:none\">No preview</div>"
                        "<div class=\"info\">"
                        "<div class=\"name\">" + name + "<span class=\"score\">" + sim_pct + "</span></div>"
                        "<div class=\"meta\">" + cat + " | " + ft + " | ID:" + str(item.media_file_id) + " | co:" + str(item.company_id) + "</div>"
                        "<div class=\"desc\">" + desc + "</div>"
                        "<div class=\"tags\">tags: " + tags + "</div>"
                        "<div style=\"margin-top:6px\"><a href=\"/api/v1/prompt/" + str(item.media_file_id) + "\" target=\"_blank\" style=\"font-size:12px;color:#2563eb;text-decoration:none\">Show Prompt</a></div>"
                        "</div></div>"
                    )
                results_html = "".join(parts)
        except Exception as e:
            logger.exception("Search failed")
            results_html = f'<div class="empty" style="color:#c00">Error: {e}</div>'

    # Build category options with HTML entities
    # HTML entities in value attr -> browser decodes to Chinese before form submit
    # Server receives decoded Chinese, so compare against actual Chinese chars
    categories = [
        ("", "All"),
        ("&#x573a;&#x666f;", "&#x573a;&#x666f;"),    # &#x573a;&#x666f;
        ("&#x89d2;&#x8272;", "&#x89d2;&#x8272;"),    # &#x89d2;&#x8272;
        ("&#x9053;&#x5177;", "&#x9053;&#x5177;"),    # &#x9053;&#x5177;
    ]
    # Map: HTML entity value -> actual Chinese for server-side comparison
    cat_options = "\n          ".join(
        f'<option value="{val}" {_sel(category, val)}>{label}</option>'
        for val, label in categories
    )

    # Build top_k options
    tk_options = "\n          ".join(
        f'<option value="{k}" {_sel(str(top_k), str(k))}>{k}</option>'
        for k in [5, 10, 20]
    )

    html = SEARCH_FORM.format(
        company_id=company_id,
        entity=entity,
        q=q,
        cat_options=cat_options,
        tk_options=tk_options,
        prompt=prompt_html or "",
        results=results_html,
    )

    return HTMLResponse(content=html)




@app.get("/ui", response_class=HTMLResponse)

async def search_ui_alias():
    """Redirect alias."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host=API_HOST, port=API_PORT, log_level="info")
