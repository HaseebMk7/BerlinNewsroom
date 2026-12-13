"""Instrumented tool wrappers for the Part 2 briefing agent.

Exposes the four core tools required by the brief:
- classify_topic(text)           # Part 1 classifier wrapped as a tool
- search_archive(query, ...)     # Hybrid BM25 + Word/Char TF-IDF + topic filter
- get_article(article_id)        # Full archive article lookup
- check_claim(doc, claim)        # Strict claim verification with evidence sentences

Every invocation is timed, logged into the trace, and checked against max_tool_calls.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from sourcera_briefing.archive import NewsArchive
from sourcera_briefing.checker import check_claim as run_check_claim
from sourcera_briefing.llm_client import LLMClientProtocol, UsageLedger
from sourcera_briefing.part1_classifier import TopicClassifier
from sourcera_briefing.schemas import (
    Article,
    ClaimCheckResult,
    SearchHit,
    ToolCallRecord,
    TopicPrediction,
)


class ToolLimitExceededError(RuntimeError):
    """Raised when the agent reaches its configured maximum tool calls."""


class BriefingToolkit:
    """Thread-safe, limit-enforcing toolkit attached to a single briefing run."""

    def __init__(
        self,
        *,
        archive: NewsArchive,
        classifier: TopicClassifier,
        llm_client: LLMClientProtocol,
        checker_model: str,
        ledger: UsageLedger,
        max_tool_calls: int = 24,
        max_cost_usd: float = 0.25,
    ) -> None:
        self.archive = archive
        self.classifier = classifier
        self.llm_client = llm_client
        self.checker_model = checker_model
        self.ledger = ledger
        self.max_tool_calls = max_tool_calls
        self.max_cost_usd = max_cost_usd
        self.tool_calls: list[ToolCallRecord] = []
        self._lock = threading.Lock()

    def _reserve_tool_slot(self, tool_name: str, arguments: dict[str, Any]) -> int:
        """Atomically enforce max_tool_calls and reserve a deterministic trace slot."""
        with self._lock:
            if len(self.tool_calls) >= self.max_tool_calls:
                self.tool_calls.append(
                    ToolCallRecord(
                        tool_name=tool_name,
                        arguments=arguments,
                        status="budget_blocked",
                        latency_ms=0.0,
                        result_summary=f"Blocked: reached max_tool_calls={self.max_tool_calls}",
                    )
                )
                raise ToolLimitExceededError(
                    f"Reached max_tool_calls={self.max_tool_calls} before calling {tool_name}."
                )
            slot = len(self.tool_calls)
            self.tool_calls.append(
                ToolCallRecord(
                    tool_name=tool_name,
                    arguments=arguments,
                    status="error",
                    latency_ms=0.0,
                    result_summary="pending",
                )
            )
            return slot

    def _finish_tool_slot(self, slot: int, record: ToolCallRecord) -> None:
        with self._lock:
            self.tool_calls[slot] = record

    def classify_topic(self, text: str, top_k: int = 3) -> TopicPrediction:
        args = {"text_preview": text[:120], "top_k": top_k}
        slot = self._reserve_tool_slot("classify_topic", args)
        t0 = time.perf_counter()
        pred = self.classifier.predict(text=text, top_k=top_k)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self._finish_tool_slot(
            slot,
            ToolCallRecord(
                tool_name="classify_topic",
                arguments=args,
                status="ok",
                latency_ms=ms,
                result_summary=f"{pred.predicted_topic} (conf={pred.confidence:.2f})",
            ),
        )
        return pred

    def search_archive(
        self,
        query: str,
        top_k: int = 8,
        topic: str | None = None,
    ) -> list[SearchHit]:
        args: dict[str, Any] = {"query": query, "top_k": top_k}
        if topic:
            args["topic"] = topic
        slot = self._reserve_tool_slot("search_archive", args)
        t0 = time.perf_counter()
        hits = self.archive.search(query=query, top_k=top_k, topic=topic)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        top_bm25 = hits[0].bm25_score if hits else 0.0
        top_tfidf = hits[0].tfidf_score if hits else 0.0
        self._finish_tool_slot(
            slot,
            ToolCallRecord(
                tool_name="search_archive",
                arguments=args,
                status="ok",
                latency_ms=ms,
                result_summary=(
                    f"{len(hits)} hits (top_bm25={top_bm25:.2f}, top_tfidf={top_tfidf:.3f})"
                ),
            ),
        )
        return hits

    def get_article(self, article_id: str) -> Article | None:
        args = {"article_id": article_id}
        slot = self._reserve_tool_slot("get_article", args)
        t0 = time.perf_counter()
        article = self.archive.get_article(article_id)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self._finish_tool_slot(
            slot,
            ToolCallRecord(
                tool_name="get_article",
                arguments=args,
                status="ok" if article is not None else "error",
                latency_ms=ms,
                result_summary=(
                    f"len={len(article.text)} chars, topic={article.predicted_topic}"
                    if article is not None
                    else "not_found"
                ),
            ),
        )
        return article

    def check_claim(
        self,
        doc: str,
        claim: str,
        cited_article_ids: list[str] | None = None,
    ) -> ClaimCheckResult:
        args = {
            "cited_article_ids": cited_article_ids or [],
            "claim_preview": claim[:140],
            "doc_chars": len(doc),
        }
        slot = self._reserve_tool_slot("check_claim", args)
        t0 = time.perf_counter()
        try:
            result = run_check_claim(
                doc=doc,
                claim=claim,
                llm_client=self.llm_client,
                model=self.checker_model,
                ledger=self.ledger,
                max_cost_usd=self.max_cost_usd,
            )
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._finish_tool_slot(
                slot,
                ToolCallRecord(
                    tool_name="check_claim",
                    arguments=args,
                    status="budget_blocked",
                    latency_ms=ms,
                    result_summary=str(exc)[:120],
                ),
            )
            raise
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self._finish_tool_slot(
            slot,
            ToolCallRecord(
                tool_name="check_claim",
                arguments=args,
                status="ok",
                latency_ms=ms,
                result_summary=f"{result.label} (conf={result.confidence:.2f})",
            ),
        )
        return result
