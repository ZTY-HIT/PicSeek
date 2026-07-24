"""Search helpers: filter expression builders + L2-to-cosine."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


CATEGORY_TO_FORGE_TYPES: Dict[str, List[str]] = {
    "场景": ["location", "scene"],
    "角色": ["character"],
    "道具": ["prop"],
}


def category_to_forge_types(category: str) -> List[str]:
    """Convert user-facing category to DB forge_type values."""
    return CATEGORY_TO_FORGE_TYPES.get(category, [])


def build_filter_expr(
    company_id: str,
    category: Optional[str] = None,
    world_forge_name_like: Optional[str] = None,
    keyword: Optional[str] = None,
) -> str:
    """Build a Milvus filter expression string from search filters.
    
    All text matching uses Milvus `like` with `%` wildcards (functionally
    equivalent to PostgreSQL `~` regex for our use case).
    """
    parts: List[str] = []

    # Mandatory: company_id isolation (multi-tenant)
    parts.append(f'company_id == "{company_id}"')

    # Category → forge_type filter
    if category:
        forge_types = category_to_forge_types(category)
        if forge_types:
            quoted = ", ".join(f'"{ft}"' for ft in forge_types)
            parts.append(f"forge_type in [{quoted}]")

    # world_forge_name fuzzy match
    if world_forge_name_like:
        escaped = world_forge_name_like.replace('"', '\"')
        parts.append(f'world_forge_name like "%{escaped}%"')

    # Keyword on tags OR description
    if keyword:
        escaped = keyword.replace('"', '\"')
        # Split into individual words for multi-term matching
        words = escaped.split()
        if len(words) > 1:
            # Multi-word: each word must appear in either field
            word_exprs = []
            for w in words:
                if w.strip():
                    word_exprs.append(
                        f'(tags like "%{w}%" or description like "%{w}%")'
                    )
            if word_exprs:
                parts.append("(" + " and ".join(word_exprs) + ")")
        else:
            parts.append(f'(tags like "%{escaped}%" or description like "%{escaped}%")')

    return " and ".join(parts) if parts else ""


def l2_to_cosine(l2_dist: float) -> float:
    """Convert L2 distance to cosine similarity.

    For L2-normalized vectors: cosine_sim = 1 - (l2_dist^2 / 2)
    Clamped to [0, 1].
    """
    return max(0.0, min(1.0, 1.0 - (l2_dist ** 2) / 2.0))


def apply_scalar_filters(
    rows: List[Dict[str, Any]],
    filters: Optional[Dict[str, Optional[str]]],
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """Post-filter Milvus results in application layer (fallback for complex filters).

    If the filter expression was already passed to Milvus.search(), this is a no-op.
    Used only when we need to do regex-level matching that Milvus `like` can't express.
    """
    if filters is None:
        return rows[:top_k]

    result: List[Dict[str, Any]] = []
    for row in rows:
        if _row_matches_filters(row, filters):
            result.append(row)
        if len(result) >= top_k:
            break

    return result


def _row_matches_filters(row: Dict[str, Any], filters: Dict[str, Optional[str]]) -> bool:
    """Check if a single row matches user-provided filters."""
    category = filters.get("category")
    if category:
        allowed = set(category_to_forge_types(category))
        if (row.get("forge_type") or "").strip() not in allowed:
            return False

    wfn = filters.get("world_forge_name_like")
    if wfn:
        if wfn not in (row.get("world_forge_name") or ""):
            return False

    kw = filters.get("keyword")
    if kw:
        tags = (row.get("tags") or "").lower()
        desc = (row.get("description") or "").lower()
        kw_lower = kw.lower()
        if kw_lower not in tags and kw_lower not in desc:
            return False

    return True
