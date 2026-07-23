"""Milvus client wrapper for PicSeek v2.1.

Uses Milvus Lite (embedded) — zero external dependencies, data stored as local file.
pymilvus MilvusClient is synchronous; wrapped with asyncio.to_thread for FastAPI.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from pymilvus import DataType, MilvusClient

logger = logging.getLogger(__name__)

COLLECTION_NAME = "picseek_v2"
VECTOR_DIM = 768


SCHEMA_FIELDS: List[Dict[str, Any]] = [
    {"name": "id", "dtype": DataType.INT64, "is_primary": True, "auto_id": True},
    {"name": "media_file_id", "dtype": DataType.INT64},
    {"name": "file_name", "dtype": DataType.VARCHAR, "max_length": 512},
    {"name": "http_path", "dtype": DataType.VARCHAR, "max_length": 1024},
    {"name": "world_forge_name", "dtype": DataType.VARCHAR, "max_length": 256},
    {"name": "forge_type", "dtype": DataType.VARCHAR, "max_length": 64},
    {"name": "category", "dtype": DataType.VARCHAR, "max_length": 32},
    {"name": "tags", "dtype": DataType.VARCHAR, "max_length": 2048},
    {"name": "description", "dtype": DataType.VARCHAR, "max_length": 4096},
    {"name": "prompt", "dtype": DataType.VARCHAR, "max_length": 4096},
    {"name": "pic_vec", "dtype": DataType.FLOAT_VECTOR, "dim": VECTOR_DIM},
    {"name": "indexed_at", "dtype": DataType.VARCHAR, "max_length": 64},
]

INDEX_PARAMS: Dict[str, Any] = {
    "field_name": "pic_vec",
    "index_type": "HNSW",
    "metric_type": "L2",
    "params": {"M": 16, "efConstruction": 200},
}


class PicSeekDB:
    """Synchronous MilvusClient wrapper for PicSeek.

    All I/O methods are synchronous (pymilvus requirement).
    Callers in async context should use `asyncio.to_thread()`.
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._client: Optional[MilvusClient] = None

    # ---- Lifecycle ----

    def connect(self) -> None:
        """Create MilvusClient and ensure collection + indexes exist."""
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._client = MilvusClient(self._db_path)
        self._ensure_collection()
        self._ensure_index()
        logger.info("Milvus connected: %s", self._db_path)

    def close(self) -> None:
        """Release the client (no-op for Milvus Lite, kept for API symmetry)."""
        self._client = None
        logger.info("Milvus client closed")

    # ---- Collection management ----

    def _ensure_collection(self) -> None:
        """Create collection if it doesn't exist."""
        assert self._client is not None
        if self._client.has_collection(COLLECTION_NAME):
            logger.info("Collection '%s' exists", COLLECTION_NAME)
            return
        self._client.create_collection(
            collection_name=COLLECTION_NAME,
            dimension=VECTOR_DIM,
            metric_type="L2",
            auto_id=True,
            enable_dynamic_field=False,
            fields=SCHEMA_FIELDS,
        )
        logger.info("Collection '%s' created", COLLECTION_NAME)

    def _ensure_index(self) -> None:
        """Create HNSW index if not already indexed."""
        assert self._client is not None
        try:
            idx_info = self._client.list_indexes(COLLECTION_NAME)
            if any(i.get("field_name") == "pic_vec" for i in idx_info):
                logger.info("Index already exists on pic_vec")
                return
        except Exception:
            pass  # collection may not have any indexes yet
        self._client.create_index(
            collection_name=COLLECTION_NAME,
            index_params=[INDEX_PARAMS],
        )
        # Also create scalar indexes
        self._client.create_scalar_index(
            collection_name=COLLECTION_NAME,
            field_name="media_file_id",
            index_type="STL_SORT",
        )
        self._client.create_scalar_index(
            collection_name=COLLECTION_NAME,
            field_name="forge_type",
            index_type="STL_SORT",
        )
        logger.info("Indexes created")

    # ---- CRUD ----

    def insert(
        self,
        data: List[Dict[str, Any]],
        upsert: bool = False,
    ) -> Dict[str, Any]:
        """Insert or upsert records."""
        assert self._client is not None
        return self._client.insert(
            collection_name=COLLECTION_NAME,
            data=data,
        )  # type: ignore[no-any-return]

    def upsert_by_media_id(
        self,
        media_file_id: int,
        data: Dict[str, Any],
    ) -> None:
        """Upsert a single record by media_file_id.

        Milvus 3.x doesn't support native UPSERT by scalar key,
        so we delete existing + insert new.
        """
        assert self._client is not None
        # Delete existing
        self._client.delete(
            collection_name=COLLECTION_NAME,
            filter=f"media_file_id == {media_file_id}",
        )
        # Insert new
        self._client.insert(
            collection_name=COLLECTION_NAME,
            data=[data],
        )

    def search(
        self,
        vector: List[float],
        limit: int = 10,
        filter_expr: str = "",
        output_fields: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Vector ANN search with optional scalar filter."""
        assert self._client is not None
        if output_fields is None:
            output_fields = [
                "media_file_id", "http_path", "file_name",
                "world_forge_name", "forge_type", "category",
                "tags", "description", "prompt",
            ]
        kwargs: Dict[str, Any] = {
            "collection_name": COLLECTION_NAME,
            "data": [vector],
            "limit": limit,
            "output_fields": output_fields,
        }
        if filter_expr:
            kwargs["filter"] = filter_expr
        results = self._client.search(**kwargs)  # type: ignore[arg-type]
        if not results or not results[0]:
            return []
        return results[0]  # list of hits

    def query(
        self,
        filter_expr: str = "",
        output_fields: Optional[List[str]] = None,
        limit: int = 10000,
    ) -> List[Dict[str, Any]]:
        """Scalar query (no vector, pure filter)."""
        assert self._client is not None
        if output_fields is None:
            output_fields = [
                "media_file_id", "http_path", "world_forge_name",
                "forge_type", "category", "tags", "description",
            ]
        kwargs: Dict[str, Any] = {
            "collection_name": COLLECTION_NAME,
            "filter": filter_expr,
            "output_fields": output_fields,
            "limit": limit,
        }
        return self._client.query(**kwargs)  # type: ignore[arg-type]

    def count(self, filter_expr: str = "") -> int:
        """Count records, optionally filtered."""
        assert self._client is not None
        kwargs: Dict[str, Any] = {
            "collection_name": COLLECTION_NAME,
            "filter": filter_expr,
        }
        results = self._client.query(**kwargs)  # type: ignore[arg-type]
        return len(results)

    # ---- Entity dictionary helpers ----

    def get_distinct_entities(self) -> List[Dict[str, Any]]:
        """Return distinct (world_forge_name, forge_type, category) tuples.

        We can't do true DISTINCT in Milvus; fetch all and deduplicate in app layer.
        """
        assert self._client is not None

        # Load collection to enable querying
        self._client.load_collection(COLLECTION_NAME)

        # Get all records with non-empty world_forge_name
        results = self._client.query(
            collection_name=COLLECTION_NAME,
            filter='world_forge_name != ""',
            output_fields=["world_forge_name", "forge_type", "category"],
            limit=50000,
        )
        # Deduplicate
        seen: set = set()
        distinct: List[Dict[str, Any]] = []
        for r in results:
            key = (r.get("world_forge_name", ""), r.get("forge_type", ""))
            if key not in seen:
                seen.add(key)
                distinct.append(r)
        return distinct
