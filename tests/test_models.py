"""Tests for models/schemas.py (Pydantic validation)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from database.search import category_to_forge_types


class TestParseRequest:
    def test_valid(self):
        from models.schemas import ParseRequest
        req = ParseRequest(description="萧炎的面馆")
        assert req.description == "萧炎的面馆"

    def test_empty_raises(self):
        from models.schemas import ParseRequest
        with pytest.raises(ValidationError):
            ParseRequest(description="")


class TestSearchRequest:
    def test_valid_with_filters(self):
        from models.schemas import SearchRequest, SearchFilters
        filters = SearchFilters(category="场景")
        req = SearchRequest(query="面馆", filters=filters)
        assert req.query == "面馆"
        assert req.filters.category == "场景"

    def test_valid_no_filters(self):
        from models.schemas import SearchRequest
        req = SearchRequest(query="面馆")
        assert req.filters is None

    def test_top_k_bounds(self):
        from models.schemas import SearchRequest
        req = SearchRequest(query="test", top_k=1)
        assert req.top_k == 1
        req = SearchRequest(query="test", top_k=50)
        assert req.top_k == 50


class TestSearchFilters:
    def test_category_to_forge_types(self):
        assert "location" in category_to_forge_types("场景")
        assert "scene" in category_to_forge_types("场景")
        assert "character" in category_to_forge_types("角色")
        assert "prop" in category_to_forge_types("道具")


class TestFeedbackRequest:
    def test_valid(self):
        from models.schemas import FeedbackRequest
        req = FeedbackRequest(media_file_id=42, action="get_prompt")
        assert req.media_file_id == 42


class TestIndexRequest:
    def test_valid(self):
        from models.schemas import IndexRequest
        req = IndexRequest(
            media_file_id=1,
            http_path="http://example.com/img.jpg",
            world_forge_name="面馆",
            forge_type="location",
            category="场景",
        )
        assert req.media_file_id == 1
        assert req.world_forge_name == "面馆"


class TestHealthResponse:
    def test_defaults(self):
        from models.schemas import HealthResponse
        resp = HealthResponse()
        assert resp.status == "ok"
        assert resp.db_connected is False
