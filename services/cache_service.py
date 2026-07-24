"""Image caching service: download from intranet HTTP and cache locally with MD5 key."""

from __future__ import annotations

import hashlib
import logging
import os

import httpx

logger = logging.getLogger(__name__)


def cache_key(http_path: str) -> str:
    """Generate a unique cache filename from the image URL."""
    return hashlib.md5(http_path.encode()).hexdigest()


def cache_path(http_path: str, cache_dir: str) -> str:
    """Return the local filesystem path for a cached image."""
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"{cache_key(http_path)}.jpg")


def is_cached(http_path: str, cache_dir: str) -> bool:
    """Check whether the image is already cached locally."""
    return os.path.isfile(cache_path(http_path, cache_dir))


async def ensure_cached(http_path: str, cache_dir: str) -> str:
    """Ensure the image is cached locally; download if needed.

    Returns the local file path.
    """
    local = cache_path(http_path, cache_dir)
    if os.path.isfile(local):
        return local

    logger.info("Downloading: %s", http_path)
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(60.0, connect=15.0),
        follow_redirects=True,
        trust_env=False,
        headers={"User-Agent": "PicSeek/2.1"},
    ) as client:
        resp = await client.get(http_path)
        resp.raise_for_status()

    with open(local, "wb") as f:
        f.write(resp.content)

    logger.debug("Cached: %s -> %s", http_path, local)
    return local
