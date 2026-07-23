"""Shared fixtures for PicSeek v2.1 tests (Milvus edition)."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest


@pytest.fixture
def mock_db():
    """Mock PicSeekDB returning canned Milvus search/query results."""
    db = MagicMock()

    # Default: return empty search result
    db.search.return_value = []
    db.query.return_value = []
    db.count.return_value = 0

    # For entity dict loading
    db.get_distinct_entities.return_value = [
        {"world_forge_name": "萧炎", "forge_type": "character", "category": "角色"},
        {"world_forge_name": "王可", "forge_type": "character", "category": "角色"},
        {"world_forge_name": "宴会厅", "forge_type": "location", "category": "场景"},
        {"world_forge_name": "面馆", "forge_type": "location", "category": "场景"},
        {"world_forge_name": "地铁站入口", "forge_type": "scene", "category": "场景"},
        {"world_forge_name": "芝士蛋糕", "forge_type": "prop", "category": "道具"},
        {"world_forge_name": "收音机", "forge_type": "prop", "category": "道具"},
    ]

    return db


@pytest.fixture
def entity_dict():
    """Pre-populated EntityDictionary with test data."""
    from database.dict import EntityDictionary

    d = EntityDictionary()
    d.add("萧炎", "character", "角色")
    d.add("王可", "character", "角色")
    d.add("宴会厅", "location", "场景")
    d.add("面馆", "location", "场景")
    d.add("地铁站入口", "scene", "场景")
    d.add("芝士蛋糕", "prop", "道具")
    d.add("收音机", "prop", "道具")
    return d


@pytest.fixture
def mock_embedder():
    """Mock M2Embedding returning fixed vectors."""
    embedder = MagicMock()
    embedder.encode_text = MagicMock(return_value=np.ones(768, dtype="float32"))
    embedder.encode_image = MagicMock(return_value=np.ones(768, dtype="float32"))
    return embedder


def make_milvus_hit(
    media_file_id: int = 1,
    http_path: str = "http://example.com/img.jpg",
    world_forge_name: str = "面馆",
    forge_type: str = "location",
    category: str = "场景",
    tags: str = "室内,温馨",
    description: str = "一间温馨的面馆",
    distance: float = 0.1,
) -> dict:
    """Helper to create a Milvus search result hit dict."""
    return {
        "id": media_file_id,
        "distance": distance,
        "entity": {
            "media_file_id": media_file_id,
            "http_path": http_path,
            "world_forge_name": world_forge_name,
            "forge_type": forge_type,
            "category": category,
            "tags": tags,
            "description": description,
            "prompt": "a warm noodle shop",
        },
    }
