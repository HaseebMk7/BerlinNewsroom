"""Tests for Pydantic schema invariants, cost/step guardrails, and checker eval pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel, ValidationError

from sourcera_briefing.agent import BriefingAgent
from sourcera_briefing.archive import NewsArchive
from sourcera_briefing.config import Settings
from sourcera_briefing.eval_checker import evaluate_checker
from sourcera_briefing.llm_client import BudgetExceededError, OfflineMockLLMClient, UsageLedger
from sourcera_briefing.part1_classifier import TopicClassifier, build_baseline_pipeline
from sourcera_briefing.schemas import (
    AgentLimits,
    Article,
    BriefingOutput,
    ClaimCheckResult,
    ExecutionTrace,
    VerifiedBullet,
)

T = TypeVar("T", bound=BaseModel)


def test_briefing_output_rejects_unverified_bullet() -> None:
    limits = AgentLimits(max_steps=10, max_tool_calls=15, max_cost_usd=0.25, max_rewrites_per_bullet=1)
    trace = ExecutionTrace(
        mode="offline_mock",
        planner_model="mock",
        checker_model="mock",
        total_steps=3,
        total_tool_calls=2,
        prompt_tokens=10,
        completion_tokens=10,
        total_tokens=20,
        total_cost_usd=0.0,
        latency_ms=10.0,
        limits=limits,
    )
    bad_bullet = VerifiedBullet(
        text="Unsupported claim",
        cited_article_ids=["gnad-00001"],
        claim_check=ClaimCheckResult(
            label="unsupported",
            supported=False,
            confidence=0.9,
            evidence_sentences=[],
            rationale="Not in source",
        ),
    )
    with pytest.raises(ValidationError):
        BriefingOutput(
            request="Test",
            status="completed",
            coverage_note="Note",
            bullets=[bad_bullet],
            trace=trace,
        )


class ExpensiveStubClient:
    """Stub that simulates hitting the USD cost budget on the second LLM call."""

    mode = "offline_mock"

    def complete_json(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        purpose: str,
        ledger: UsageLedger,
        max_cost_usd: float | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1200,
    ) -> T:
        if max_cost_usd is not None and ledger.total_cost_usd >= max_cost_usd:
            raise BudgetExceededError("Simulated cost budget exceeded")
        # First call burns the entire budget
        ledger.record(model=model, prompt_tokens=1000, completion_tokens=500, cost_usd=0.05, latency_ms=2.0, purpose=purpose)
        if purpose == "plan_queries":
            return response_model.model_validate(
                {"search_queries": ["VW Abgasskandal"], "use_topic_filter": False, "rationale": "plan"}
            )
        raise AssertionError(f"Unexpected call after budget hit: {purpose}")


def test_agent_enforces_cost_budget_limit() -> None:
    articles = [
        Article(
            article_id="gnad-00001",
            split="train",
            text="Der VW-Abgasskandal betrifft Dieselmotoren in Österreich.",
            true_label="Wirtschaft",
            predicted_topic="Wirtschaft",
            topic_confidence=0.9,
        ),
        Article(
            article_id="gnad-00002",
            split="train",
            text="Sport Fußball Rapid Wien gewinnt das Spiel.",
            true_label="Sport",
            predicted_topic="Sport",
            topic_confidence=0.9,
        ),
    ]
    pipe = build_baseline_pipeline(seed=42)
    pipe.fit([a.text for a in articles] * 3, [0, 1] * 3)
    clf = TopicClassifier(pipeline=pipe, label_names=["Wirtschaft", "Sport"])
    archive = NewsArchive.build(articles=articles, classifier=clf)

    agent = BriefingAgent(
        archive=archive,
        classifier=clf,
        llm_client=ExpensiveStubClient(),
        limits=AgentLimits(max_steps=14, max_tool_calls=20, max_cost_usd=0.02, max_rewrites_per_bullet=1),
    )
    out = agent.run("VW-Abgasskandal")
    assert out.status == "budget_exceeded"
    assert out.trace.limit_hit is not None
    assert "budget" in out.trace.limit_hit.lower()
    assert len(out.bullets) == 0


def test_evaluate_checker_offline_pipeline(tmp_path: Path) -> None:
    settings = Settings(
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        data_cache_dir=tmp_path / "cache",
    )
    samples = [
        {
            "index": 0,
            "doc": "Austria's parliament passed a new tax reform bill in July 2015.",
            "claim": "Austria's parliament passed a new tax reform bill in July 2015.",
            "label": 1,
        },
        {
            "index": 1,
            "doc": "Austria's parliament passed a new tax reform bill in July 2015.",
            "claim": "The European Central Bank dissolved the Euro currency in 2015.",
            "label": 0,
        },
    ]
    summary = evaluate_checker(
        samples=samples,
        settings=settings,
        llm_client=OfflineMockLLMClient(),
        offline=True,
    )
    assert summary["check_claim"]["n_samples"] == 2
    assert summary["check_claim"]["accuracy"] == 1.0
    assert (tmp_path / "outputs" / "checker_eval.json").exists()
