"""Pydantic v2 schemas for Part 1 classifier, Part 2 briefing agent, and evaluation outputs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class TopicProbability(BaseModel):
    topic: str
    probability: float = Field(ge=0.0, le=1.0)


class TopicPrediction(BaseModel):
    predicted_topic: str
    confidence: float = Field(ge=0.0, le=1.0)
    top_topics: list[TopicProbability]


class Article(BaseModel):
    article_id: str
    split: Literal["train", "test"]
    text: str
    true_label: str
    predicted_topic: str | None = None
    topic_confidence: float | None = None


class SearchHit(BaseModel):
    article_id: str
    score: float
    bm25_score: float
    tfidf_score: float
    predicted_topic: str
    split: Literal["train", "test"]
    snippet: str


class ClaimCheckResult(BaseModel):
    """Structured fact-check output.

    Field order is deliberate for autoregressive JSON generation: extracting verbatim
    `evidence_sentences` and writing a sentence-by-sentence `rationale` BEFORE emitting
    `label` prevents premature commitment to 'supported' on multi-clause claims.
    """

    evidence_sentences: list[str] = Field(default_factory=list)
    rationale: str = Field(
        default="",
        description="Concise clause-by-clause check against <SOURCE_DOCUMENT> before deciding label.",
    )
    label: Literal["supported", "unsupported"]
    supported: bool
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("supported", mode="before")
    @classmethod
    def _sync_supported(cls, value: Any, info: Any) -> bool:
        if isinstance(value, bool):
            return value
        label = info.data.get("label")
        return label == "supported"


class ToolCallRecord(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: Literal["ok", "error", "budget_blocked"]
    latency_ms: float = Field(ge=0.0)
    result_summary: str = ""


class AgentLimits(BaseModel):
    max_steps: int = Field(ge=1)
    max_tool_calls: int = Field(ge=1)
    max_cost_usd: float = Field(gt=0.0)
    max_rewrites_per_bullet: int = Field(ge=0)


class ExecutionTrace(BaseModel):
    mode: Literal["openrouter", "offline_mock"]
    planner_model: str
    checker_model: str
    total_steps: int = Field(ge=0)
    total_tool_calls: int = Field(ge=0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    total_cost_usd: float = Field(ge=0.0)
    latency_ms: float = Field(ge=0.0)
    limits: AgentLimits
    limit_hit: str | None = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)


class VerifiedBullet(BaseModel):
    text: str = Field(min_length=1)
    cited_article_ids: list[str] = Field(min_length=1)
    was_rewritten: bool = False
    original_text: str | None = None
    claim_check: ClaimCheckResult


class DroppedBullet(BaseModel):
    original_text: str
    rewritten_text: str | None = None
    cited_article_ids: list[str] = Field(default_factory=list)
    reason: str
    claim_check: ClaimCheckResult


class CitedSourceSummary(BaseModel):
    article_id: str
    predicted_topic: str
    split: Literal["train", "test"]
    excerpt: str


class BriefingOutput(BaseModel):
    """Structured final output returned by the Part 2 briefing agent."""

    request: str
    language: Literal["en", "de"] = "en"
    status: Literal[
        "completed", "partial_coverage", "insufficient_coverage", "budget_exceeded"
    ]
    coverage_note: str
    predicted_topic: str | None = None
    topic_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    search_queries: list[str] = Field(default_factory=list)
    bullets: list[VerifiedBullet] = Field(default_factory=list)
    dropped_bullets: list[DroppedBullet] = Field(default_factory=list)
    sources: list[CitedSourceSummary] = Field(default_factory=list)
    trace: ExecutionTrace

    @field_validator("bullets")
    @classmethod
    def _ensure_all_bullets_supported(
        cls, bullets: list[VerifiedBullet]
    ) -> list[VerifiedBullet]:
        for bullet in bullets:
            if not bullet.claim_check.supported:
                raise ValueError(
                    "Unsupported bullet cannot appear in verified bullets; move to dropped_bullets."
                )
        return bullets
