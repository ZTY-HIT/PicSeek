"""Tests for services/parse_service.py"""

from __future__ import annotations

import pytest

from services.parse_service import _expand_span, parse_description


class TestExpandSpan:
    def test_simple(self):
        result = _expand_span("萧炎的面馆里，煮面", 3, 5)
        assert result == "萧炎的面馆"

    def test_punctuation_boundary(self):
        result = _expand_span("前面，面馆里有人", 3, 5)
        assert result == "面馆"

    def test_start_of_string(self):
        result = _expand_span("面馆里有人", 0, 2)
        assert result == "面馆"

    def test_no_punctuation(self):
        result = _expand_span("在干活的王强满头大汗", 4, 6)
        assert result == "在干活的王强"


class TestParseDescription:
    @pytest.mark.asyncio
    async def test_extract_scene_entity(self, entity_dict):
        resp = await parse_description(
            "萧炎的面馆里，他正在煮面",
            "场景",
            entity_dict,
        )
        entities = resp.parsed_entities
        assert any("面馆" in e for e in entities)

    @pytest.mark.asyncio
    async def test_extract_character_entity(self, entity_dict):
        resp = await parse_description(
            "萧炎站在古风庭院中",
            "角色",
            entity_dict,
        )
        entities = resp.parsed_entities
        assert any("萧炎" in e for e in entities)

    @pytest.mark.asyncio
    async def test_extract_prop_entity(self, entity_dict):
        resp = await parse_description(
            "桌上放着一块芝士蛋糕",
            "道具",
            entity_dict,
        )
        entities = resp.parsed_entities
        assert any("芝士蛋糕" in e for e in entities)

    @pytest.mark.asyncio
    async def test_no_match(self, entity_dict):
        resp = await parse_description(
            "完全陌生的文本",
            "场景",
            entity_dict,
        )
        assert len(resp.parsed_entities) == 0

    @pytest.mark.asyncio
    async def test_hardcoded_filters_present(self, entity_dict):
        resp = await parse_description("任意文本", "角色", entity_dict)
        hardcoded = [g for g in resp.suggested_filters if g.group_type == "hardcoded"]
        assert len(hardcoded) == 1
        options = hardcoded[0].options
        assert len(options) == 3
        matched = [o for o in options if o.matched]
        assert len(matched) == 1
        assert matched[0].value == "角色"
