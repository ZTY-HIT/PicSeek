"""Tests for database/search.py and database/dict.py (Milvus edition)."""

from __future__ import annotations

from database.dict import EntityDictionary
from database.search import build_filter_expr, l2_to_cosine, category_to_forge_types


class TestEntityDictionary:
    def test_load_and_get_names(self, entity_dict):
        names = entity_dict.get_names_by_types({"location"})
        assert "面馆" in names
        assert "宴会厅" in names

    def test_get_names_by_types_filtering(self, entity_dict):
        names = entity_dict.get_names_by_types({"character"})
        assert "萧炎" in names
        assert "王可" in names
        assert "面馆" not in names

    def test_length_sorting(self, entity_dict):
        names = entity_dict.get_names_by_types({"scene"})
        # "地铁站入口" (5 chars) should come before shorter names
        assert names[0] == "地铁站入口"

    def test_add_maintains_sort(self, entity_dict):
        entity_dict.add("新名字", "scene", "场景")
        entity_dict.add("一个非常长的名字", "scene", "场景")
        names = entity_dict.get_names_by_types({"scene"})
        assert names[0] == '一个非常长的名字'  # 7 chars, longest first
        assert "一个非常长的名字" in names  # 7 chars — should be sorted in

    def test_total_count(self, entity_dict):
        assert entity_dict.total_count == 7

    def test_get_forge_type(self, entity_dict):
        assert entity_dict.get_forge_type("萧炎") == "character"

    def test_get_category(self, entity_dict):
        assert entity_dict.get_category("面馆") == "场景"
        assert entity_dict.get_category("芝士蛋糕") == "道具"


class TestFilterExpr:
    def test_category_only(self):
        expr = build_filter_expr(category="场景")
        assert "forge_type in" in expr
        assert "location" in expr
        assert "scene" in expr

    def test_category_character(self):
        expr = build_filter_expr(category="角色")
        assert '"character"' in expr

    def test_world_forge_name_like(self):
        expr = build_filter_expr(world_forge_name_like="面馆")
        assert 'like "%面馆%"' in expr

    def test_keyword_single(self):
        expr = build_filter_expr(keyword="温馨")
        assert 'like "%温馨%"' in expr
        assert "tags" in expr
        assert "description" in expr

    def test_keyword_multi_word(self):
        expr = build_filter_expr(keyword="温馨 室内")
        assert " and " in expr
        assert "温馨" in expr
        assert "室内" in expr

    def test_combined(self):
        expr = build_filter_expr(
            category="场景",
            world_forge_name_like="面馆",
            keyword="温馨",
        )
        assert "forge_type" in expr
        assert "面馆" in expr
        assert "温馨" in expr
        assert " and " in expr

    def test_empty(self):
        assert build_filter_expr() == ""

    def test_category_to_forge_types(self):
        assert "location" in category_to_forge_types("场景")
        assert "character" in category_to_forge_types("角色")
        assert "prop" in category_to_forge_types("道具")
        assert category_to_forge_types("unknown") == []


class TestL2ToCosine:
    def test_zero_distance(self):
        assert l2_to_cosine(0.0) == 1.0

    def test_large_distance(self):
        assert l2_to_cosine(2.0) == 0.0  # 1 - 4/2 = -1 clamped to 0

    def test_typical_distance(self):
        sim = l2_to_cosine(0.5)
        assert 0.8 < sim < 0.95  # 1 - 0.25/2 = 0.875
