# database/__init__.py — PicSeek v2
# Lazy imports to avoid requiring asyncpg at import time for non-DB modules.

__all__ = ["DatabaseClient", "EntityDictionary"]

def __getattr__(name):
    if name == "DatabaseClient":
        from .client import DatabaseClient
        return DatabaseClient
    if name == "EntityDictionary":
        from .dict import EntityDictionary
        return EntityDictionary
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
