"""Tests for services/search_service.py (Milvus edition)."""

from __future__ import annotations

import pytest

from models.schemas import SearchRequest, SearchFilters, FeedbackRequest
from services.search_service import search_by_text, get_prompt_feedback


def _make_hit(
    media_file_id: int = 1,
    http_path: str = "http://example.com/img.jpg",
    world_forge_name: str = "面馆",
    forge_type: str = "location",
    category: str = "场景",
    tags: str = "室内,温馨",
    description: str = "一间温馨的面馆",
    distance: float = 0.1,
) -> dict:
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


class TestSearchByText:
    @pytest.mark.asyncio
    async def test_happy_path(self, mock_db, mock_embedder):
        mock_db.search.return_value = [_make_hit()]
        mock_db.count.return_value = 10

        request = SearchRequest(query="面馆", top_k=5)
        resp = await search_by_text(request, mock_db, mock_embedder)

        assert len(resp.results) == 1
        assert resp.results[0].world_forge_name == "面馆"
        assert resp.results[0].similarity > 0.9
        assert resp.total_indexed == 10

    @pytest.mark.asyncio
    async def test_empty_results(self, mock_db, mock_embedder):
        mock_db.search.return_value = []
        mock_db.count.return_value = 0

        request = SearchRequest(query="不存在的描述", top_k=5)
        resp = await search_by_text(request, mock_db, mock_embedder)

        assert len(resp.results) == 0

    @pytest.mark.asyncio
    async def test_with_filters(self, mock_db, mock_embedder):
        mock_db.search.return_value = [_make_hit()]
        mock_db.count.return_value = 1

        filters = SearchFilters(
            category="场景",
            world_forge_name_regex="面馆",
            keyword="温馨",
        )
        request = SearchRequest(query="面馆", top_k=5, filters=filters)
        resp = await search_by_text(request, mock_db, mock_embedder)

        assert len(resp.results) == 1


class TestPromptFeedback:
    @pytest.mark.asyncio
    async def test_feedback_found(self, mock_db):
        mock_db.query.return_value = [{
            "media_file_id": 1,
            "http_path": "http://example.com/img.jpg",
            "prompt": "a warm noodle shop",
            "world_forge_name": "面馆",
            "tags": "室内,温馨",
        }]

        request = FeedbackRequest(media_file_id=1, action="get_prompt")
        resp = await get_prompt_feedback(request, mock_db)

        assert resp.prompt == "a warm noodle shop"
        assert resp.world_forge_name == "面馆"

    @pytest.mark.asyncio
    async def test_feedback_not_found(self, mock_db):
        mock_db.query.return_value = []

        request = FeedbackRequest(media_file_id=999, action="get_prompt")
        resp = await get_prompt_feedback(request, mock_db)

        assert resp.media_file_id == 999
        assert resp.prompt == ""
