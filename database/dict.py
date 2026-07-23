"""In-memory entity dictionary for query parsing.

Loads distinct (world_forge_name, forge_type, category) from Milvus at startup.
Groups names by forge_type, sorted by length descending for greedy match.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, Iterable, List

if TYPE_CHECKING:
    from database.client import PicSeekDB

logger = logging.getLogger(__name__)


class EntityDictionary:
    """In-memory dictionary of known world_forge_names grouped by forge_type.

    Usage:
        d = EntityDictionary()
        d.load(db)        # sync, call via to_thread if needed
        names = d.get_names_by_types({"character", "location"})
        d.add("new_name", "character", "角色")
    """

    def __init__(self) -> None:
        # forge_type -> list of names, sorted by length descending
        self._by_type: Dict[str, List[str]] = {}
        # name -> forge_type
        self._type_map: Dict[str, str] = {}
        # name -> category
        self._category_map: Dict[str, str] = {}

    def load(self, db: "PicSeekDB") -> None:
        """Load distinct entities from Milvus collection."""
        rows = db.get_distinct_entities()
        self._by_type.clear()
        self._type_map.clear()
        self._category_map.clear()

        for row in rows:
            name: str = row.get("world_forge_name", "") or ""
            ft: str = row.get("forge_type", "") or ""
            cat: str = row.get("category", "") or ""
            if not name:
                continue
            self._by_type.setdefault(ft, []).append(name)
            self._type_map[name] = ft
            self._category_map[name] = cat

        # Sort each group by length descending (longer names matched first)
        for ft in self._by_type:
            self._by_type[ft].sort(key=len, reverse=True)

        logger.info(
            "EntityDictionary loaded: %d names across %d forge_types",
            sum(len(v) for v in self._by_type.values()),
            len(self._by_type),
        )

    def get_names_by_types(self, types: Iterable[str]) -> List[str]:
        """Return all names belonging to any of the given forge_types, longest first."""
        result: List[str] = []
        for ft in types:
            if ft in self._by_type:
                result.extend(self._by_type[ft])
        return result

    def get_forge_type(self, name: str) -> str:
        """Look up forge_type for a given name."""
        return self._type_map.get(name, "")

    def get_category(self, name: str) -> str:
        """Look up category for a given name."""
        return self._category_map.get(name, "")

    def add(self, name: str, forge_type: str, category: str) -> None:
        """Dynamically add a new entity, maintaining length sort."""
        if name in self._type_map:
            return
        self._type_map[name] = forge_type
        self._category_map[name] = category
        group = self._by_type.setdefault(forge_type, [])
        group.append(name)
        group.sort(key=len, reverse=True)

    @property
    def total_count(self) -> int:
        return sum(len(v) for v in self._by_type.values())
