"""Context-Rot-Lab: deterministic LLM context window positioning and pruning benchmark."""

from .engine import (
    BUDGET_LEVELS,
    POSITION_BANDS,
    STRATEGY_LABELS,
    build_dataset,
    evaluate_all,
    score_bm25,
)

__all__ = [
    "BUDGET_LEVELS",
    "POSITION_BANDS",
    "STRATEGY_LABELS",
    "build_dataset",
    "evaluate_all",
    "score_bm25",
]
