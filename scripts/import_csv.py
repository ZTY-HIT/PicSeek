"""Import media_pics.csv into Milvus (one-time batch job).

Usage (server):
    conda activate m2-encoder
    python scripts/import_csv.py

Reads media_pics.csv, downloads each image from intranet HTTP, encodes
with M2-Encoder, and upserts into Milvus. Skips already-indexed rows.
"""

import csv
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DEVICE, IMAGE_CACHE_DIR, MILVUS_DB_PATH
from database.client import PicSeekDB
from embedding.m2_embedding import M2Embedding
from services.cache_service import ensure_cached

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("import_csv")

CSV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "media_pics.csv")
BATCH_SIZE = 10


def load_csv(path: str) -> list[dict]:
    """Read CSV and return list of row dicts."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    logger.info("CSV loaded: %d rows", len(rows))
    return rows


def main() -> None:
    logger.info("PicSeek CSV Import Tool")
    logger.info("  DEVICE: %s", DEVICE)
    logger.info("  CSV: %s", CSV_PATH)
    logger.info("  Milvus: %s", MILVUS_DB_PATH)

    # Init
    db = PicSeekDB(MILVUS_DB_PATH)
    db.connect()
    logger.info("Milvus connected. Indexed count: %d", db.count())

    # Quick connectivity test (optional, via IMAGE_SERVER_URL)
    import httpx
    test_url = os.environ.get("IMAGE_SERVER_URL", "")
    if test_url:
        try:
            r = httpx.get(test_url, timeout=httpx.Timeout(10.0, connect=5.0), trust_env=False)
            logger.info("Image server reachable: %s (status %d)", test_url, r.status_code)
        except Exception as e:
            logger.error("Image server unreachable: %s — %s", test_url, e)
            logger.error("Please verify: curl -I %s", test_url)
            db.close()
            return

    logger.info("Loading M2-Encoder (this may take 30-60s on first run)...")
    embedder = M2Embedding(device=DEVICE)
    logger.info("Model loaded")

    # Read CSV
    rows = load_csv(CSV_PATH)
    total = len(rows)
    indexed = 0
    skipped = 0
    errors = 0
    t0 = time.time()

    for i, row in enumerate(rows):
        try:
            media_file_id = int(row["media_file_id"])

            # Check if already indexed
            existing = db.query(
                filter_expr=f"media_file_id == {media_file_id}",
                output_fields=["media_file_id"],
                limit=1,
            )
            if existing:
                skipped += 1
                if i % 100 == 0:
                    logger.info("Progress: %d/%d (indexed=%d skipped=%d errors=%d)",
                                i, total, indexed, skipped, errors)
                continue

            # Download and encode
            http_path = row["http_path"].strip()
            if not http_path:
                logger.warning("Row %d: empty http_path, skipping", i)
                errors += 1
                continue

            try:
                local_path = asyncio_get_or_sync(ensure_cached, http_path, IMAGE_CACHE_DIR)
            except Exception:
                logger.warning("Row %d: download failed for %s", i, http_path)
                errors += 1
                continue

            # Encode
            from PIL import Image
            img = Image.open(local_path).convert("RGB")
            vec = embedder.encode_image(img)
            vec_list = vec.tolist() if hasattr(vec, "tolist") else list(vec)

            # Clean data
            tags = row.get("tags", "") or ""
            description = row.get("description", "") or ""
            prompt = row.get("prompt", "") or ""
            if prompt == "NULL":
                prompt = ""

            # Insert
            data = {
                "media_file_id": media_file_id,
                "file_name": row.get("file_name", ""),
                "http_path": http_path,
                "world_forge_name": row.get("world_forge_name", ""),
                "forge_type": row.get("forge_type", ""),
                "category": row.get("category", ""),
                "tags": tags,
                "description": description,
                "prompt": prompt,
                "create_by": row.get("create_by", ""),
                "company_id": row.get("company_id", ""),
                "vector": vec_list,
                "indexed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            db.upsert_by_media_id(media_file_id, data)
            indexed += 1

            if i % 50 == 0:
                elapsed = time.time() - t0
                rate = (indexed + skipped) / max(elapsed, 1)
                logger.info("Progress: %d/%d (idx=%d skp=%d err=%d) %.1f img/s",
                            i, total, indexed, skipped, errors, rate)

        except Exception as e:
            logger.error("Row %d failed: %s", i, e)
            errors += 1

    elapsed = time.time() - t0
    logger.info("=" * 50)
    logger.info("Import complete!")
    logger.info("  Total rows: %d", total)
    logger.info("  Indexed: %d", indexed)
    logger.info("  Skipped (already indexed): %d", skipped)
    logger.info("  Errors: %d", errors)
    logger.info("  Time: %.1fs (%.1f img/s)", elapsed, indexed / max(elapsed, 1))
    logger.info("=" * 50)

    db.close()


def asyncio_get_or_sync(func, *args):
    """Call async function synchronously via asyncio.run()."""
    import asyncio
    return asyncio.run(func(*args))


if __name__ == "__main__":
    main()