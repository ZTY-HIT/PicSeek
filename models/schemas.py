"""Pydantic request/response models for PicSeek v2."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


# ============================================================
# Parse
# ============================================================

class ParseRequest(BaseModel):
    description: str = Field(..., min_length=1, description="User input description text")


class FilterOption(BaseModel):
    value: str = Field(..., description="Filter value")
    label: str = Field("", description="Display label, defaults to value")
    matched: bool = Field(False, description="Whether this option is suggested by auto-detection")


class FilterGroup(BaseModel):
    group_type: str = Field(..., description="'hardcoded' or 'dynamic'")
    field: str = Field(..., description="DB field name, e.g. 'world_forge_name'")
    label: str = Field("", description="Display label for the filter group")
    options: List[FilterOption] = Field(default_factory=list)


class ParseResponse(BaseModel):
    suggested_filters: List[FilterGroup] = Field(default_factory=list)
    parsed_entities: List[str] = Field(default_factory=list)
    elapsed_ms: float = Field(0.0)


# ============================================================
# Search
# ============================================================

class SearchFilters(BaseModel):
    company_id: str = Field(..., min_length=1, description="Company ID for multi-tenant isolation (required)")
    category: Optional[str] = Field(None, description="Scene type: 场景/角色/道具")
    world_forge_name_regex: Optional[str] = Field(None, description="Like pattern for DB world_forge_name column")
    keyword: Optional[str] = Field(None, description="Keyword search on tags + description")


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Search query text")
    top_k: int = Field(10, ge=1, le=50, description="Number of results to return")
    filters: Optional[SearchFilters] = Field(None)


class SearchResultItem(BaseModel):
    media_file_id: int
    http_path: str
    world_forge_name: str = ""
    category: str = ""
    forge_type: str = ""
    description: str = ""
    tags: str = ""
    create_by: str = ""
    company_id: str = ""
    similarity: float = Field(0.0, ge=0.0, le=1.0)


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResultItem] = Field(default_factory=list)
    total_indexed: int = 0
    elapsed_ms: float = 0.0


# ============================================================
# Feedback
# ============================================================

class FeedbackRequest(BaseModel):
    media_file_id: int = Field(..., description="ID of the image to get prompt for")
    action: str = Field("get_prompt", description="Action type")


class FeedbackResponse(BaseModel):
    media_file_id: int
    http_path: str = ""
    prompt: str = ""
    world_forge_name: str = ""
    tags: str = ""


# ============================================================
# Index
# ============================================================

class IndexRequest(BaseModel):
    media_file_id: int = Field(..., description="Unique media file ID")
    http_path: str = Field(..., min_length=1, description="Image URL on intranet")
    world_forge_name: str = Field("", description="Entity name")
    forge_type: str = Field("", description="character/location/prop/scene")
    category: str = Field("", description="场景/角色/道具")
    tags: Optional[str] = Field(None)
    description: Optional[str] = Field(None)
    create_by: Optional[str] = Field(None, description="Creator user ID")
    company_id: Optional[str] = Field(None, description="Company ID for multi-tenant isolation")


class IndexResponse(BaseModel):
    media_file_id: int
    status: str = Field("indexed", description="'indexed' or 'updated'")
    indexed_at: str = ""


# ============================================================
# Health
# ============================================================

class HealthResponse(BaseModel):
    status: str = "ok"
    db_connected: bool = False
    model_loaded: bool = False
    entity_count: int = 0
