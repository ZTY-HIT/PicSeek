"""Query parsing: entity extraction with context expansion."""

from __future__ import annotations

import logging
import time
from typing import Iterable, List, Tuple

from database.dict import EntityDictionary
from database.search import CATEGORY_TO_FORGE_TYPES
from models.schemas import FilterGroup, FilterOption, ParseResponse

logger = logging.getLogger(__name__)

_PUNCTUATION = set("，。；、！？\n ,;!?\t")


def _expand_span(text: str, match_start: int, match_end: int) -> str:
    """Expand matched span backwards to include preceding modifier words.

    Stops at punctuation or beginning of text.
    """
    start = match_start
    while start > 0 and text[start - 1] not in _PUNCTUATION:
        start -= 1
    return text[start:match_end].strip()


def _extract_entities(
    description: str,
    target_forge_types: Iterable[str],
    entity_dict: EntityDictionary,
) -> List[Tuple[str, str]]:
    """Extract known entity names with context from the description.

    Returns list of (expanded_name, forge_type).
    """
    candidates = entity_dict.get_names_by_types(target_forge_types)
    result: List[Tuple[str, str]] = []

    for name in candidates:
        pos = description.find(name)
        if pos == -1:
            continue
        expanded = _expand_span(description, pos, pos + len(name))
        ft = entity_dict.get_forge_type(name)
        if expanded not in {r[0] for r in result}:
            result.append((expanded, ft))

    return result


async def parse_description(
    description: str,
    category: str,
    entity_dict: EntityDictionary,
) -> ParseResponse:
    """Parse user description and return suggested filters.

    Args:
        description: User input text
        category: User-selected category (场景/角色/道具)
        entity_dict: In-memory entity dictionary
    """
    t0 = time.perf_counter()

    target_types: Iterable[str] = CATEGORY_TO_FORGE_TYPES.get(category, set())
    entities = _extract_entities(description, target_types, entity_dict)

    # --- hardcoded group: three category options ---
    hardcoded_options = []
    for cat in ("场景", "角色", "道具"):
        hardcoded_options.append(
            FilterOption(value=cat, label=cat, matched=(cat == category))
        )

    hardcoded_group = FilterGroup(
        group_type="hardcoded",
        field="category",
        label="图片类型",
        options=hardcoded_options,
    )

    filter_groups: List[FilterGroup] = [hardcoded_group]

    # --- dynamic group: extracted entities ---
    if entities:
        dynamic_options: List[FilterOption] = []
        seen: set = set()
        for expanded_name, ft in entities:
            if expanded_name not in seen:
                seen.add(expanded_name)
                dynamic_options.append(
                    FilterOption(value=expanded_name, label=expanded_name, matched=True)
                )

        if dynamic_options:
            dynamic_group = FilterGroup(
                group_type="dynamic",
                field="world_forge_name",
                label="匹配到的实体",
                options=dynamic_options,
            )
            filter_groups.append(dynamic_group)

    elapsed = (time.perf_counter() - t0) * 1000.0

    return ParseResponse(
        suggested_filters=filter_groups,
        parsed_entities=[e[0] for e in entities],
        elapsed_ms=round(elapsed, 2),
    )
