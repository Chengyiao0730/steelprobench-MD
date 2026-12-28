"""Typed contracts for model callbacks and LangGraph state."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, TypedDict


AgentPayload = dict[str, Any]
AgentResult = dict[str, Any]


class AgentCall(Callable[[AgentPayload], AgentResult]):
    """A user-supplied model/API function that returns a parsed JSON object."""


class AgentCallbacks(TypedDict):
    """Base, principle, figure-association, and source-review roles."""

    main_agent: AgentCall
    principle_analyst: AgentCall
    image_analyst: AgentCall
    source_verifier: AgentCall


class ArticleInput(TypedDict):
    """One parsed article (from JSON or XML) and its source location."""

    source_path: str
    relative_path: str
    article: dict[str, Any]
    load_error: dict[str, str] | None
    figures: list[dict[str, Any]]
    figure_error: dict[str, str] | None
    screening: dict[str, Any]


class ArticlePlanState(TypedDict, total=False):
    """State passed to the article-wide base extractor."""

    article_id: str
    relative_path: str
    source_context: dict[str, Any]
    article_plan: dict[str, Any]
    base_extraction: dict[str, Any]
    # Repair-loop fields populated when Agent 4 routes a BASE_EXTRACTION_ERROR back to Agent 1.
    force_stage: str
    repair_round: int
    repair_issues: list[dict[str, Any]]
    repair_feedback: dict[str, Any] | None


class RecordState(TypedDict, total=False):
    """State for one independently resumable JSONL extraction record."""

    article_id: str
    relative_path: str
    source_context: dict[str, Any]
    article_plan: dict[str, Any]
    record_plan: dict[str, Any]
    base_record: dict[str, Any]
    base_records: list[dict[str, Any]]
    record_id: str
    record_order: int
    state_path: str
    instructions: dict[str, Any]
    complete_entry: dict[str, Any]
    figure_candidates: list[dict[str, Any]]
    figure_ids: list[str]
    image_analysis_error: dict[str, Any] | None
    principle_error: dict[str, Any] | None
    source_verification: dict[str, Any]
    verification_error: dict[str, Any] | None
    record_result: dict[str, Any]
    # Internal control/context fields used by the repair queues.
    force_stage: str
    figure_review_context: list[dict[str, Any]]
    repair_round: int
    repair_history: list[dict[str, Any]]
    repair_issues: list[dict[str, Any]]
    repair_feedback: dict[str, Any] | None


class PrincipleStageOutput(TypedDict):
    """Output from the independent principle-analysis graph."""

    complete_entry: dict[str, Any]
    principle_error: dict[str, Any] | None


class VerificationStageOutput(TypedDict):
    """Output from the independent source-verification graph."""

    source_verification: dict[str, Any]
    verification_error: dict[str, Any] | None


class FigureStageOutput(TypedDict):
    """Output from caption-based figure association for one record."""

    figure_ids: list[str]
    image_analysis_error: dict[str, Any] | None


class RecordOutput(TypedDict):
    """Finalized record written to either the dataset or review JSONL."""

    record_result: dict[str, Any]


def as_agent_result(value: Mapping[str, Any], role: str) -> AgentResult:
    """Copy and validate a callback result before storing it in graph state."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{role} callback must return a mapping, got {type(value).__name__}")
    return dict(value)
