"""Claim verification (`check_claim`) for both Part 2 briefing agent and AggreFact evaluation."""

from __future__ import annotations

from sourcera_briefing.llm_client import LLMClientProtocol, UsageLedger
from sourcera_briefing.schemas import ClaimCheckResult


CHECK_CLAIM_SYSTEM_PROMPT = """You are a strict newsroom fact-checker verifying whether a claim is fully supported by a provided source document.

Editorial verification rubric:
1. Base your judgment EXCLUSIVELY on <SOURCE_DOCUMENT>. Never use outside world knowledge.
2. Output label="supported" (and supported=true) ONLY IF every atomic factual assertion in <CLAIM> — including entities, roles, numbers, dates, locations, causal/temporal links, scope, and who said/did what — is directly stated in or strictly entailed by <SOURCE_DOCUMENT>.
3. Output label="unsupported" (and supported=false) if ANY part of <CLAIM>:
   - adds details, numbers, dates, entities, or context not present in <SOURCE_DOCUMENT>;
   - contradicts <SOURCE_DOCUMENT> or swaps/conflates entities, quotes, or attributions;
   - overstates uncertainty (e.g., turning a proposal, rumour, allegation, or estimate into a confirmed fact).
4. Cross-lingual grounding: <SOURCE_DOCUMENT> and <CLAIM> may be in different languages (e.g., German article and English claim). Accurate translation or concise faithful paraphrase of facts directly stated in <SOURCE_DOCUMENT> is "supported".
5. Generate fields in order: first extract 1 to 3 exact verbatim `evidence_sentences` from <SOURCE_DOCUMENT>, next write a non-empty `rationale` checking EVERY sentence and atomic detail of <CLAIM> against <SOURCE_DOCUMENT> (explicitly noting any missing/altered detail), and only then output `label`, `supported`, and `confidence` (0.0 to 1.0).
"""


def check_claim(
    doc: str,
    claim: str,
    *,
    llm_client: LLMClientProtocol,
    model: str,
    ledger: UsageLedger,
    max_cost_usd: float | None = None,
) -> ClaimCheckResult:
    """Verify whether `doc` strictly supports `claim`.

    Returns a Pydantic-validated ClaimCheckResult with label, supported bool,
    confidence, verbatim evidence_sentences, and rationale.
    """
    clean_doc = (doc or "").strip()
    clean_claim = (claim or "").strip()
    if not clean_doc or not clean_claim:
        return ClaimCheckResult(
            label="unsupported",
            supported=False,
            confidence=1.0,
            evidence_sentences=[],
            rationale="Missing source document or claim text.",
        )

    # Guard against excessively long concatenated multi-article contexts while keeping full facts
    truncated_doc = clean_doc[:14_000]
    user_prompt = (
        f"<SOURCE_DOCUMENT>\n{truncated_doc}\n</SOURCE_DOCUMENT>\n\n"
        f"<CLAIM>\n{clean_claim}\n</CLAIM>\n\n"
        "Verify every detail of <CLAIM> against <SOURCE_DOCUMENT> strictly."
    )

    result = llm_client.complete_json(
        model=model,
        system_prompt=CHECK_CLAIM_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=ClaimCheckResult,
        purpose="check_claim",
        ledger=ledger,
        max_cost_usd=max_cost_usd,
        temperature=0.0,
        max_tokens=450,
    )
    # Guarantee label <-> supported consistency even if an LLM drifts
    is_supported = result.label == "supported"
    return ClaimCheckResult(
        label="supported" if is_supported else "unsupported",
        supported=is_supported,
        confidence=round(float(result.confidence), 4),
        evidence_sentences=list(result.evidence_sentences[:3]),
        rationale=result.rationale.strip(),
    )
