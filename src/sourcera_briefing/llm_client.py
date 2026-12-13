"""OpenRouter LLM client with token/cost/latency accounting, budget guard, and offline mock mode."""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from openai import OpenAI
from pydantic import BaseModel

from sourcera_briefing.config import Settings, estimate_cost_usd, get_settings

T = TypeVar("T", bound=BaseModel)


class BudgetExceededError(RuntimeError):
    """Raised when an LLM call would exceed the configured USD spend cap."""


@dataclass
class UsageLedger:
    """Thread-safe per-run accounting of tokens, cost, and latency."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    llm_calls: int = 0
    llm_latency_ms: float = 0.0
    call_log: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def check_budget(self, max_cost_usd: float | None, purpose: str) -> None:
        if max_cost_usd is None:
            return
        with self._lock:
            spent = self.total_cost_usd
        if spent >= max_cost_usd:
            raise BudgetExceededError(
                f"Cost budget exceeded before '{purpose}': "
                f"${spent:.5f} >= ${max_cost_usd:.5f}"
            )

    def record(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        latency_ms: float,
        purpose: str,
    ) -> None:
        with self._lock:
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.total_tokens += prompt_tokens + completion_tokens
            self.total_cost_usd += cost_usd
            self.llm_calls += 1
            self.llm_latency_ms += latency_ms
            self.call_log.append(
                {
                    "purpose": purpose,
                    "model": model,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "cost_usd": round(cost_usd, 6),
                    "latency_ms": round(latency_ms, 1),
                }
            )


class LLMClientProtocol(Protocol):
    """Minimal structured-JSON client interface shared by OpenRouter and offline mock."""

    mode: str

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
    ) -> T: ...


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM response, tolerating markdown fences or preambles."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty LLM response when JSON object was expected.")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        parsed = json.loads(fence_match.group(1))
        if isinstance(parsed, dict):
            return parsed

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"Could not extract valid JSON object from response: {text[:240]!r}")


class OpenRouterClient:
    """OpenAI-SDK wrapper targeting OpenRouter with exact usage and cost tracking."""

    mode = "openrouter"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.openrouter_api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. Add it to .env or pass --offline for dry runs."
            )
        self.client = OpenAI(
            api_key=self.settings.openrouter_api_key,
            base_url=self.settings.openrouter_base_url,
            default_headers={
                "HTTP-Referer": "https://sourcera.news",
                "X-Title": "Sourcera AI Engineer Take-Home",
            },
            timeout=60.0,
            max_retries=2,
        )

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
        ledger.check_budget(max_cost_usd, purpose)

        schema_hint = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        full_system = (
            f"{system_prompt}\n\n"
            "Return ONLY a single valid JSON object matching this JSON Schema "
            "(no markdown fences, no commentary):\n"
            f"{schema_hint}"
        )

        t0 = time.perf_counter()
        response = self.client.chat.completions.create(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": full_system},
                {"role": "user", "content": user_prompt},
            ],
            extra_body={"usage": {"include": True}},
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        usage = response.usage
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)

        # OpenRouter returns actual USD spend on usage.cost when usage.include=True
        cost_usd: float | None = None
        if usage is not None:
            raw_cost = getattr(usage, "cost", None)
            if raw_cost is None and hasattr(usage, "model_extra") and usage.model_extra:
                raw_cost = usage.model_extra.get("cost")
            if raw_cost is not None:
                try:
                    cost_usd = float(raw_cost)
                except (TypeError, ValueError):
                    cost_usd = None
        if cost_usd is None:
            cost_usd = estimate_cost_usd(model, prompt_tokens, completion_tokens)

        ledger.record(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            purpose=purpose,
        )

        content = response.choices[0].message.content or ""
        data = extract_json_object(content)
        return response_model.model_validate(data)


class OfflineMockLLMClient:
    """Zero-cost deterministic mock LLM for offline development and pytest verification.

    Uses real retrieval/article text supplied in the prompts so the entire LangGraph
    pipeline (planning, coverage check, drafting, verification, rewrite-once, dropping,
    and guardrails) can be exercised cleanly without spending OpenRouter budget.
    """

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
        ledger.check_budget(max_cost_usd, purpose)
        t0 = time.perf_counter()
        payload = self._dispatch(purpose=purpose, user_prompt=user_prompt)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        # Record zero spend with realistic synthetic token count estimates
        prompt_toks = max(1, len(user_prompt) // 4)
        comp_toks = max(1, len(json.dumps(payload)) // 4)
        ledger.record(
            model=f"offline-mock({model})",
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            cost_usd=0.0,
            latency_ms=latency_ms,
            purpose=purpose,
        )
        return response_model.model_validate(payload)

    def _dispatch(self, purpose: str, user_prompt: str) -> dict[str, Any]:
        if purpose == "plan_queries":
            return self._mock_plan_queries(user_prompt)
        if purpose == "draft_briefing":
            return self._mock_draft_briefing(user_prompt)
        if purpose == "check_claim":
            return self._mock_check_claim(user_prompt)
        if purpose == "rewrite_bullet":
            return self._mock_rewrite_bullet(user_prompt)
        raise ValueError(f"Unknown mock purpose: {purpose}")

    def _mock_plan_queries(self, user_prompt: str) -> dict[str, Any]:
        m = re.search(r"Newsroom request:\s*(.+)", user_prompt)
        req = m.group(1).strip() if m else user_prompt[:120]
        # Build clean focused queries from the request
        cleaned = re.sub(r"[?:!\"„“]", " ", req)
        tokens = [t for t in cleaned.split() if len(t) > 2]
        q1 = " ".join(tokens[:6]) or req
        q2 = " ".join(tokens[:3]) if len(tokens) > 3 else q1
        queries = [q1] if q1 == q2 else [q1, q2]
        return {
            "search_queries": queries,
            "use_topic_filter": False,
            "rationale": "Offline mock planner derived lexical search queries from the request.",
        }

    def _mock_draft_briefing(self, user_prompt: str) -> dict[str, Any]:
        req_match = re.search(r"Newsroom request:\s*(.+)", user_prompt)
        req = req_match.group(1).strip() if req_match else ""
        # Extract articles embedded as `[ARTICLE gnad-XXXXX | ...]\n<text>`
        blocks = re.findall(
            r"\[ARTICLE\s+(gnad-\d+)[^\]]*\]\s*\n(.*?)(?=\n\[ARTICLE\s+gnad-|\Z)",
            user_prompt,
            flags=re.DOTALL,
        )
        # Check for obvious out-of-coverage modern entities absent from all articles
        lower_corpus = "\n".join(txt.lower() for _, txt in blocks)
        key_entities = [
            tok.lower()
            for tok in re.findall(r"[A-Za-zÄÖÜäöüß0-9]{4,}", req)
            if tok.lower()
            not in {
                "dass", "wie", "was", "wer", "sind", "und", "oder", "für", "über",
                "arbeit", "stand", "wahl", "passiert", "bedeutet", "verändert",
                "verlief", "kandidaten", "redaktionen", "österreich", "abwicklung",
            }
        ]
        if not blocks or (
            key_entities and not any(ent in lower_corpus for ent in key_entities)
        ):
            return {
                "has_coverage": False,
                "coverage_note": (
                    "The 2015-2016 derStandard archive does not contain articles "
                    f"covering the key topic requested: '{req}'."
                ),
                "bullets": [],
            }

        bullets = []
        for art_id, text in blocks[:4]:
            # Take the first crisp sentence from the source article so mock claims are grounded
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if len(s.strip()) > 30]
            excerpt = sentences[0] if sentences else text.strip()[:220]
            bullets.append(
                {
                    "text": f"According to archive reporting ({art_id}): {excerpt}",
                    "cited_article_ids": [art_id],
                }
            )
        return {
            "has_coverage": len(bullets) > 0,
            "coverage_note": (
                f"Grounded in {len(bullets)} archive articles (offline mock draft; "
                "run with OPENROUTER_API_KEY for full English newsroom synthesis)."
            ),
            "bullets": bullets,
        }

    def _mock_check_claim(self, user_prompt: str) -> dict[str, Any]:
        doc_match = re.search(
            r"<SOURCE_DOCUMENT>\s*(.*?)\s*</SOURCE_DOCUMENT>",
            user_prompt,
            flags=re.DOTALL,
        )
        claim_match = re.search(
            r"<CLAIM>\s*(.*?)\s*</CLAIM>", user_prompt, flags=re.DOTALL
        )
        doc = doc_match.group(1).strip() if doc_match else ""
        claim = claim_match.group(1).strip() if claim_match else ""

        doc_sentences = [
            s.strip() for s in re.split(r"(?<=[.!?])\s+", doc) if len(s.strip()) > 15
        ]
        claim_tokens = {
            t.lower()
            for t in re.findall(r"[A-Za-zÄÖÜäöüß0-9]{4,}", claim)
            if t.lower() not in {"according", "archive", "reporting", "gnad", "that", "with", "from"}
        }
        best_sent = ""
        best_overlap = 0.0
        for sent in doc_sentences:
            sent_tokens = {
                t.lower() for t in re.findall(r"[A-Za-zÄÖÜäöüß0-9]{4,}", sent)
            }
            if not claim_tokens:
                continue
            overlap = len(claim_tokens & sent_tokens) / len(claim_tokens)
            if overlap > best_overlap:
                best_overlap = overlap
                best_sent = sent

        supported = best_overlap >= 0.45
        return {
            "label": "supported" if supported else "unsupported",
            "supported": supported,
            "confidence": round(min(0.95, max(0.55, best_overlap if supported else 1.0 - best_overlap)), 2),
            "evidence_sentences": [best_sent] if best_sent else [],
            "rationale": (
                f"Offline lexical-overlap check ({best_overlap:.2f} content-token overlap)."
            ),
        }

    def _mock_rewrite_bullet(self, user_prompt: str) -> dict[str, Any]:
        doc_match = re.search(
            r"<SOURCE_DOCUMENT>\s*(.*?)\s*</SOURCE_DOCUMENT>",
            user_prompt,
            flags=re.DOTALL,
        )
        doc = doc_match.group(1).strip() if doc_match else ""
        sentences = [
            s.strip() for s in re.split(r"(?<=[.!?])\s+", doc) if len(s.strip()) > 25
        ]
        if not sentences:
            return {
                "can_support": False,
                "rewritten_text": "",
                "reason": "No supporting sentence found in cited source.",
            }
        return {
            "can_support": True,
            "rewritten_text": sentences[0],
            "reason": "Narrowed claim strictly to the verbatim source statement.",
        }
