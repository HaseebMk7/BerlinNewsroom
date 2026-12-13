"""Tests for LangGraph BriefingAgent control flow, verification, rewrite-once, dropping, and limits."""

from __future__ import annotations

from typing import Any, TypeVar

from pydantic import BaseModel

from sourcera_briefing.agent import BriefingAgent
from sourcera_briefing.archive import NewsArchive
from sourcera_briefing.llm_client import OfflineMockLLMClient, UsageLedger
from sourcera_briefing.part1_classifier import TopicClassifier, build_baseline_pipeline
from sourcera_briefing.schemas import AgentLimits, Article, BriefingOutput

T = TypeVar("T", bound=BaseModel)


def _make_mini_env() -> tuple[NewsArchive, TopicClassifier]:
    articles = [
        Article(
            article_id="gnad-00001",
            split="train",
            text=(
                "Der VW-Abgasskandal betrifft in Österreich rund 363.000 Fahrzeuge "
                "des Volkswagen-Konzerns. Die Staatsanwaltschaft prüft Ermittlungen "
                "wegen manipulierter Abgaswerte bei Dieselmotoren."
            ),
            true_label="Wirtschaft",
            predicted_topic="Wirtschaft",
            topic_confidence=0.91,
        ),
        Article(
            article_id="gnad-00002",
            split="test",
            text=(
                "Volkswagen kündigte eine Rückrufaktion für betroffene Dieselfahrzeuge "
                "ab Jänner 2016 an. Umweltorganisationen fordern schärfere Kontrollen."
            ),
            true_label="Wirtschaft",
            predicted_topic="Wirtschaft",
            topic_confidence=0.89,
        ),
        Article(
            article_id="gnad-00003",
            split="train",
            text=(
                "In Wien kritisieren Konsumentenschützer die Informationspolitik von VW "
                "und verlangen volle Transparenz für geschädigte Autokäufer."
            ),
            true_label="Inland",
            predicted_topic="Inland",
            topic_confidence=0.84,
        ),
        Article(
            article_id="gnad-00004",
            split="train",
            text=(
                "Redaktionen in Wien diskutieren über neue Arbeitszeiten und digitale "
                "Abos im Zeitungsmarkt des Jahres 2015."
            ),
            true_label="Etat",
            predicted_topic="Etat",
            topic_confidence=0.90,
        ),
    ]
    # Tiny classifier trained on same toy topics
    train_texts = [a.text for a in articles] * 3
    label_names = ["Wirtschaft", "Inland", "Etat"]
    label_map = {n: i for i, n in enumerate(label_names)}
    train_labels = [label_map[a.true_label] for a in articles] * 3
    pipe = build_baseline_pipeline(seed=42)
    pipe.fit(train_texts, train_labels)
    clf = TopicClassifier(pipeline=pipe, label_names=label_names)
    archive = NewsArchive.build(articles=articles, classifier=clf)
    return archive, clf


class ScriptedRewriteDropClient:
    """Deterministic LLM stub that tests:
    - Bullet 1: passes verification immediately
    - Bullet 2: fails first check, gets rewritten once, passes second check
    - Bullet 3: fails first check, gets rewritten once, STILL fails -> dropped & listed!
    """

    mode = "offline_mock"

    def __init__(self) -> None:
        self.check_calls = 0
        self.rewrite_calls = 0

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
        ledger.record(model=model, prompt_tokens=100, completion_tokens=50, cost_usd=0.001, latency_ms=5.0, purpose=purpose)

        if purpose == "plan_queries":
            payload: dict[str, Any] = {
                "search_queries": ["VW Abgasskandal Österreich", "Volkswagen Diesel Rückruf"],
                "use_topic_filter": False,
                "rationale": "Test plan",
            }
        elif purpose == "draft_briefing":
            payload = {
                "has_coverage": True,
                "coverage_note": "Archive covers the VW emissions scandal in Austria.",
                "bullets": [
                    {
                        "text": "Around 363,000 Volkswagen Group vehicles in Austria are affected by the emissions scandal.",
                        "cited_article_ids": ["gnad-00001"],
                    },
                    {
                        "text": "Volkswagen announced a global recall starting in March 2018 with cash payouts.",
                        "cited_article_ids": ["gnad-00002"],
                    },
                    {
                        "text": "Austrian prosecutors already jailed the VW CEO in Vienna.",
                        "cited_article_ids": ["gnad-00003"],
                    },
                ],
            }
        elif purpose == "check_claim":
            self.check_calls += 1
            if "363,000" in user_prompt:
                payload = {
                    "label": "supported",
                    "supported": True,
                    "confidence": 0.96,
                    "evidence_sentences": ["Der VW-Abgasskandal betrifft in Österreich rund 363.000 Fahrzeuge des Volkswagen-Konzerns."],
                    "rationale": "Directly stated.",
                }
            elif "January 2016" in user_prompt:
                payload = {
                    "label": "supported",
                    "supported": True,
                    "confidence": 0.93,
                    "evidence_sentences": ["Volkswagen kündigte eine Rückrufaktion für betroffene Dieselfahrzeuge ab Jänner 2016 an."],
                    "rationale": "Rewritten bullet matches source.",
                }
            else:
                payload = {
                    "label": "unsupported",
                    "supported": False,
                    "confidence": 0.95,
                    "evidence_sentences": [],
                    "rationale": "Claim introduces dates or penalties not present in source.",
                }
        elif purpose == "rewrite_bullet":
            self.rewrite_calls += 1
            if "gnad-00002" in user_prompt:
                payload = {
                    "can_support": True,
                    "rewritten_text": "Volkswagen announced a recall for affected diesel vehicles starting in January 2016.",
                    "reason": "Corrected recall date to January 2016 and removed unsupported cash payouts.",
                }
            else:
                payload = {
                    "can_support": True,
                    "rewritten_text": "Still unsupported claim about jail sentences.",
                    "reason": "Attempted rewrite.",
                }
        else:
            raise ValueError(purpose)

        return response_model.model_validate(payload)


def test_agent_verify_rewrite_once_and_drop_invariant() -> None:
    archive, clf = _make_mini_env()
    stub = ScriptedRewriteDropClient()
    agent = BriefingAgent(archive=archive, classifier=clf, llm_client=stub)

    out = agent.run("VW-Abgasskandal: Was ist passiert und was bedeutet es für Österreich?")
    assert isinstance(out, BriefingOutput)

    # 2 bullets kept (1 passed directly, 1 rewritten once and passed), 1 dropped after failing twice.
    assert len(out.bullets) == 2
    assert len(out.dropped_bullets) == 1
    assert out.bullets[0].was_rewritten is False
    assert out.bullets[1].was_rewritten is True
    assert "January 2016" in out.bullets[1].text
    assert out.bullets[1].original_text is not None
    assert "March 2018" in out.bullets[1].original_text

    # Dropped bullet must be recorded with its original text, rewritten text, and checker result
    dropped = out.dropped_bullets[0]
    assert "jailed" in dropped.original_text
    assert dropped.rewritten_text is not None
    assert dropped.claim_check.supported is False

    # Rewrite happened exactly once per unsupported bullet (never infinite loop)
    assert stub.rewrite_calls == 2
    assert out.trace.total_cost_usd > 0.0
    assert out.trace.total_tool_calls >= 6


def test_agent_refuses_out_of_coverage_request() -> None:
    archive, clf = _make_mini_env()
    agent = BriefingAgent(
        archive=archive,
        classifier=clf,
        llm_client=OfflineMockLLMClient(),
    )
    out = agent.run("Wie hat ChatGPT die Arbeit in Redaktionen verändert?")
    assert out.status == "insufficient_coverage"
    assert len(out.bullets) == 0
    assert "ChatGPT" in out.coverage_note or "not cover" in out.coverage_note.lower() or "does not" in out.coverage_note.lower()


def test_agent_enforces_hard_tool_call_limit() -> None:
    archive, clf = _make_mini_env()
    tight_limits = AgentLimits(
        max_steps=10,
        max_tool_calls=2,
        max_cost_usd=0.25,
        max_rewrites_per_bullet=1,
    )
    agent = BriefingAgent(
        archive=archive,
        classifier=clf,
        llm_client=OfflineMockLLMClient(),
        limits=tight_limits,
    )
    out = agent.run("VW-Abgasskandal: Was ist passiert?")
    assert out.trace.limit_hit is not None
    assert "max_tool_calls" in out.trace.limit_hit
    assert out.status == "budget_exceeded"
    assert len(out.bullets) == 0  # Never returns unverified bullets
