"""The answering agent — a LangGraph pipeline over per-org FAQ
stores, with semantic retrieval, grounding guards, and EN→AM
translation. `answer()` is the public entry point."""
from .graph import answer  # noqa: F401
from .knowledge import (Fact, KnowledgeStore, get_store,  # noqa: F401
                        pick_tenant)
from .detect import detect_lang  # noqa: F401
