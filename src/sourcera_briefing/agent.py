"""Part 2: Grounded LangGraph briefing agent over the ~10k 10kGNAD archive.

Why LangGraph?
LangGraph gives us an explicit typed State, deterministic verification edges, and a
bounded rewrite-once loop. Unlike an unconstrained ReAct loop, the graph architecturally
guarantees that every returned bullet passes `check_claim` before reaching the editor,
while hard step, tool-call, and USD cost limits prevent runaway loops.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from sourcera_briefing.archive import NewsArchive
from sourcera_briefing.config import Settings, get_settings
from sourcera_briefing.llm_client import (
    BudgetExceededError,
    LLMClientProtocol,
    OfflineMockLLMClient,
    OpenRouterClient,
    UsageLedger,
)
from sourcera_briefing.part1_classifier import TopicClassifier
from sourcera_briefing.schemas import (
    AgentLimits,
    BriefingOutput,
    CitedSourceSummary,
    ClaimCheckResult,
    DroppedBullet,
    ExecutionTrace,
    VerifiedBullet,
)
from sourcera_briefing.tools import BriefingToolkit, ToolLimitExceededError


# ---------------------------------------------------------------------------
# Internal LLM structured output contracts
# ---------------------------------------------------------------------------


class QueryPlan(BaseModel):
    search_queries: list[str] = Field(min_length=1, max_length=3)
    use_topic_filter: bool = False
    rationale: str = ""


class DraftBulletItem(BaseModel):
    text: str = Field(min_length=5)
    cited_article_ids: list[str] = Field(min_length=1, max_length=3)


class DraftResponse(BaseModel):
    has_coverage: bool
    coverage_note: str
    bullets: list[DraftBulletItem] = Field(default_factory=list, max_length=5)


class RewriteResponse(BaseModel):
    can_support: bool
    rewritten_text: str = ""
    reason: str = ""


# ---------------------------------------------------------------------------
# LangGraph State
# ---------------------------------------------------------------------------


class BriefingState(TypedDict, total=False):
    request: str
    language: Literal["en", "de"]
    step_count: int
    predicted_topic: str | None
    topic_confidence: float | None
    search_queries: list[str]
    use_topic_filter: bool
    search_hits: list[dict[str, Any]]
    fetched_articles: dict[str, dict[str, Any]]
    has_coverage: bool
    coverage_note: str
    draft_bullets: list[dict[str, Any]]
    limit_hit: str | None
    final_output: dict[str, Any] | None


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

PLAN_SYSTEM_PROMPT = """You are a newsroom research planner searching an archive of ~10,000 German articles from the Austrian newspaper derStandard (mostly 2015-2016).

Given a newsroom request and the predicted derStandard topic from our topic classifier:
1. Produce 2 to 3 concise, high-signal German search queries (3 to 6 keywords each) to retrieve relevant archive articles.
2. Keep exact proper nouns, Austrian political/business terms, and key German compounds (e.g., "VW Abgasskandal Österreich", "Hypo Alpe Adria Heta", "Bundespräsidentenwahl Kandidaten").
3. If the request is about a modern or non-2015/2016 topic (e.g., ChatGPT), STILL include the exact core entity ("ChatGPT Redaktionen") in the search queries so retrieval honestly reveals zero coverage rather than drifting to generic words.
4. Set `use_topic_filter=true` ONLY if the request cleanly belongs to a single desk and the predicted topic confidence is high (>= 0.70). For cross-desk stories (e.g., VW scandal spans Wirtschaft, Panorama, Web), set `use_topic_filter=false`.
"""


def _draft_system_prompt(language: Literal["en", "de"]) -> str:
    lang_instruction = (
        "Write all briefing bullets and coverage_note in clear, concise journalistic ENGLISH "
        "(translating facts accurately from the German source articles)."
        if language == "en"
        else "Write all briefing bullets and coverage_note in clear, concise journalistic GERMAN."
    )
    return f"""You are a senior newsroom briefing editor at Sourcera.
Your job is to produce a short, strictly source-grounded briefing (3 to 5 bullets) answering a newsroom request using ONLY the provided archive articles from derStandard (2015-2016).

CRITICAL RULES:
1. {lang_instruction}
2. COVERAGE CHECK FIRST: Inspect whether the provided articles genuinely cover the specific subject, entity, or event in the request.
   - If the archive does NOT cover the request (for example, an entity or post-2016 event like ChatGPT does not appear in the articles, even if generic words like "Redaktionen" or "Arbeit" appear), you MUST set `has_coverage=false`, `bullets=[]`, and explain clearly in `coverage_note` that the archive does not cover the requested topic.
   - NEVER answer from outside/model memory.
3. STRICT GROUNDING: If the archive covers the request, write 3 to 5 concise bullets (1-2 crisp sentences each).
   - Every single bullet MUST cite 1 or 2 exact `article_id` values from the provided articles (e.g., ["gnad-01234"]) in `cited_article_ids`. Do NOT embed article IDs or meta-phrases like "reported in derStandard" inside the bullet `text` itself.
   - Every name, number, date, quote, attribution, and causal claim in a bullet MUST be explicitly stated in its cited article(s). Do NOT merge unverified background knowledge, post-2016 outcomes, or details from uncited articles.
   - Preserve uncertainty/attribution from the source ("according to...", "proposed", "alleged", "expected"). Do NOT treat satirical columns, fictional dialogues, or unconfirmed prospective nominees as confirmed news facts.
4. Prefer diverse, complementary angles across the 3 to 5 bullets rather than repeating the same article verbatim.
"""


def _rewrite_system_prompt(language: Literal["en", "de"]) -> str:
    lang_word = "ENGLISH" if language == "en" else "GERMAN"
    return f"""You are a newsroom copy editor fixing a briefing bullet that failed automated fact-checking against its cited source article(s).

Instructions:
1. Read the original bullet, the fact-checker's rationale explaining what was unsupported, and the full cited source document(s).
2. If the core point CAN be stated accurately in {lang_word} using ONLY facts explicitly present in the cited source document(s), set `can_support=true` and write a tighter, strictly grounded `rewritten_text` (removing or correcting every unsupported claim, number, date, or extrapolation).
3. If the cited source document(s) do NOT actually support any useful answer to the bullet's point, set `can_support=false`, `rewritten_text=""`, and explain why in `reason`.
4. NEVER add outside knowledge. Every single fact in `rewritten_text` must be explicitly entailed by `<SOURCE_DOCUMENT>`.
"""


# ---------------------------------------------------------------------------
# Briefing Agent Graph Builder
# ---------------------------------------------------------------------------


class BriefingAgent:
    """LangGraph-powered newsroom briefing agent with verification and hard limits."""

    def __init__(
        self,
        *,
        archive: NewsArchive | None = None,
        classifier: TopicClassifier | None = None,
        llm_client: LLMClientProtocol | None = None,
        settings: Settings | None = None,
        offline: bool = False,
        limits: AgentLimits | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.classifier = classifier or TopicClassifier.load_or_train(self.settings)
        self.archive = archive or NewsArchive.load_or_build(
            settings=self.settings, classifier=self.classifier
        )
        if llm_client is not None:
            self.llm_client = llm_client
        elif offline or not self.settings.openrouter_api_key:
            self.llm_client = OfflineMockLLMClient()
        else:
            self.llm_client = OpenRouterClient(self.settings)

        self.limits = limits or AgentLimits(
            max_steps=self.settings.max_steps,
            max_tool_calls=self.settings.max_tool_calls,
            max_cost_usd=self.settings.max_cost_usd,
            max_rewrites_per_bullet=self.settings.max_rewrites_per_bullet,
        )

    def run(
        self,
        request: str,
        language: Literal["en", "de"] = "en",
        max_sources_to_fetch: int = 7,
    ) -> BriefingOutput:
        """Execute the LangGraph briefing workflow and return a validated BriefingOutput."""
        t_start = time.perf_counter()
        ledger = UsageLedger()
        toolkit = BriefingToolkit(
            archive=self.archive,
            classifier=self.classifier,
            llm_client=self.llm_client,
            checker_model=self.settings.checker_model,
            ledger=ledger,
            max_tool_calls=self.limits.max_tool_calls,
            max_cost_usd=self.limits.max_cost_usd,
        )

        graph = self._compile_graph(
            toolkit=toolkit,
            ledger=ledger,
            t_start=t_start,
            max_sources_to_fetch=max_sources_to_fetch,
        )

        initial_state: BriefingState = {
            "request": request.strip(),
            "language": language,
            "step_count": 0,
            "predicted_topic": None,
            "topic_confidence": None,
            "search_queries": [],
            "use_topic_filter": False,
            "search_hits": [],
            "fetched_articles": {},
            "has_coverage": True,
            "coverage_note": "",
            "draft_bullets": [],
            "limit_hit": None,
            "final_output": None,
        }

        result_state = graph.invoke(
            initial_state,
            config={"recursion_limit": max(6, self.limits.max_steps + 4)},
        )
        return BriefingOutput.model_validate(result_state["final_output"])

    def _compile_graph(
        self,
        *,
        toolkit: BriefingToolkit,
        ledger: UsageLedger,
        t_start: float,
        max_sources_to_fetch: int,
    ) -> Any:
        limits = self.limits
        llm_client = self.llm_client
        planner_model = self.settings.planner_model
        checker_model = self.settings.checker_model

        def _check_step_limit(state: BriefingState, node_name: str) -> tuple[int, str | None]:
            next_step = int(state.get("step_count", 0)) + 1
            if next_step > limits.max_steps:
                return next_step, f"max_steps ({limits.max_steps}) reached at {node_name}"
            return next_step, state.get("limit_hit")

        # ------------------------------------------------------------------
        # Node 1: route_and_plan
        # ------------------------------------------------------------------
        def route_and_plan(state: BriefingState) -> BriefingState:
            step, limit_hit = _check_step_limit(state, "route_and_plan")
            if limit_hit:
                return {"step_count": step, "limit_hit": limit_hit}

            req = state["request"]
            try:
                topic_pred = toolkit.classify_topic(req, top_k=3)
                top_str = ", ".join(
                    f"{t.topic} ({t.probability:.2f})" for t in topic_pred.top_topics
                )
                user_prompt = (
                    f"Newsroom request: {req}\n"
                    f"Part 1 classifier top topics: {top_str}\n"
                    "Generate focused German search queries for the derStandard 2015-2016 archive."
                )
                plan = llm_client.complete_json(
                    model=planner_model,
                    system_prompt=PLAN_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    response_model=QueryPlan,
                    purpose="plan_queries",
                    ledger=ledger,
                    max_cost_usd=limits.max_cost_usd,
                    temperature=0.0,
                    max_tokens=300,
                )
                return {
                    "step_count": step,
                    "predicted_topic": topic_pred.predicted_topic,
                    "topic_confidence": topic_pred.confidence,
                    "search_queries": plan.search_queries[:3],
                    "use_topic_filter": bool(
                        plan.use_topic_filter and topic_pred.confidence >= 0.70
                    ),
                }
            except (ToolLimitExceededError, BudgetExceededError) as exc:
                return {"step_count": step, "limit_hit": str(exc)}

        # ------------------------------------------------------------------
        # Node 2: retrieve_archive
        # ------------------------------------------------------------------
        def retrieve_archive(state: BriefingState) -> BriefingState:
            step, limit_hit = _check_step_limit(state, "retrieve_archive")
            if limit_hit:
                return {"step_count": step, "limit_hit": limit_hit}

            queries = state.get("search_queries") or [state["request"]]
            topic_filter = (
                state.get("predicted_topic") if state.get("use_topic_filter") else None
            )

            merged: dict[str, dict[str, Any]] = {}
            try:
                for q in queries:
                    hits = toolkit.search_archive(query=q, top_k=8, topic=topic_filter)
                    for hit in hits:
                        h_dict = hit.model_dump()
                        prev = merged.get(hit.article_id)
                        if prev is None:
                            merged[hit.article_id] = h_dict
                        else:
                            # Sum RRF scores across complementary queries so core
                            # overview articles rise above tangential side-stories.
                            prev["score"] = round(prev["score"] + h_dict["score"], 6)
                            prev["bm25_score"] = max(prev["bm25_score"], h_dict["bm25_score"])
                            prev["tfidf_score"] = max(prev["tfidf_score"], h_dict["tfidf_score"])

                # If topic filter yielded too few strong hits, run one unfiltered pass
                if topic_filter and len(merged) < 4:
                    hits = toolkit.search_archive(query=queries[0], top_k=8, topic=None)
                    for hit in hits:
                        h_dict = hit.model_dump()
                        prev = merged.get(hit.article_id)
                        if prev is None:
                            merged[hit.article_id] = h_dict
                        else:
                            prev["score"] = round(prev["score"] + h_dict["score"], 6)
                            prev["bm25_score"] = max(prev["bm25_score"], h_dict["bm25_score"])
                            prev["tfidf_score"] = max(prev["tfidf_score"], h_dict["tfidf_score"])
            except ToolLimitExceededError as exc:
                return {
                    "step_count": step,
                    "search_hits": list(merged.values()),
                    "limit_hit": str(exc),
                }

            ranked = sorted(
                merged.values(),
                key=lambda h: (h["bm25_score"] > 0, h["score"], h["tfidf_score"]),
                reverse=True,
            )[:10]

            if not ranked:
                return {
                    "step_count": step,
                    "search_hits": [],
                    "has_coverage": False,
                    "coverage_note": (
                        "No matching articles were found in the 10kGNAD archive for this request."
                    ),
                }

            max_tfidf = max(h["tfidf_score"] for h in ranked)
            max_bm25 = max(h["bm25_score"] for h in ranked)
            if max_tfidf < 0.04 and max_bm25 < 2.0:
                return {
                    "step_count": step,
                    "search_hits": ranked,
                    "has_coverage": False,
                    "coverage_note": (
                        "Archive retrieval scores were below the relevance threshold "
                        f"(max_bm25={max_bm25:.2f}, max_tfidf={max_tfidf:.3f}); "
                        "the corpus does not appear to cover this request."
                    ),
                }

            return {"step_count": step, "search_hits": ranked, "has_coverage": True}

        # ------------------------------------------------------------------
        # Node 3: fetch_sources
        # ------------------------------------------------------------------
        def fetch_sources(state: BriefingState) -> BriefingState:
            step, limit_hit = _check_step_limit(state, "fetch_sources")
            if limit_hit:
                return {"step_count": step, "limit_hit": limit_hit}

            hits = state.get("search_hits", [])
            fetched: dict[str, dict[str, Any]] = dict(state.get("fetched_articles", {}))

            # Reserve enough tool calls for verifying up to 5 bullets (+ possible rewrites)
            remaining_tools = limits.max_tool_calls - len(toolkit.tool_calls)
            allowed_fetches = max(1, min(max_sources_to_fetch, remaining_tools - 5))

            try:
                for hit in hits[:allowed_fetches]:
                    art_id = hit["article_id"]
                    if art_id in fetched:
                        continue
                    article = toolkit.get_article(art_id)
                    if article is not None:
                        fetched[art_id] = article.model_dump()
            except ToolLimitExceededError as exc:
                return {
                    "step_count": step,
                    "fetched_articles": fetched,
                    "limit_hit": str(exc),
                }

            if not fetched:
                return {
                    "step_count": step,
                    "fetched_articles": fetched,
                    "has_coverage": False,
                    "coverage_note": "Could not load any source articles from the archive.",
                }
            return {"step_count": step, "fetched_articles": fetched}

        # ------------------------------------------------------------------
        # Node 4: draft_briefing
        # ------------------------------------------------------------------
        def draft_briefing(state: BriefingState) -> BriefingState:
            step, limit_hit = _check_step_limit(state, "draft_briefing")
            if limit_hit:
                return {"step_count": step, "limit_hit": limit_hit}

            fetched = state.get("fetched_articles", {})
            lang = state.get("language", "en")

            article_blocks = []
            for art_id, art in fetched.items():
                # Keep each article concise enough for tight token budgets while preserving facts
                text_body = art["text"][:3200]
                article_blocks.append(
                    f"[ARTICLE {art_id} | Topic: {art.get('predicted_topic')} | Split: {art.get('split')}]\n"
                    f"{text_body}"
                )

            user_prompt = (
                f"Newsroom request: {state['request']}\n\n"
                "Retrieved derStandard archive articles:\n\n"
                + "\n\n".join(article_blocks)
                + "\n\nAssess archive coverage first. If covered, draft 3 to 5 strictly grounded bullets citing only the article IDs above."
            )

            try:
                draft = llm_client.complete_json(
                    model=planner_model,
                    system_prompt=_draft_system_prompt(lang),
                    user_prompt=user_prompt,
                    response_model=DraftResponse,
                    purpose="draft_briefing",
                    ledger=ledger,
                    max_cost_usd=limits.max_cost_usd,
                    temperature=0.0,
                    max_tokens=1100,
                )
            except BudgetExceededError as exc:
                return {"step_count": step, "limit_hit": str(exc)}

            if not draft.has_coverage or not draft.bullets:
                return {
                    "step_count": step,
                    "has_coverage": False,
                    "coverage_note": draft.coverage_note
                    or "The retrieved archive articles do not cover the requested topic.",
                    "draft_bullets": [],
                }

            bullets_state: list[dict[str, Any]] = []
            for item in draft.bullets[:5]:
                # Keep deduplicated citation order
                cited_ids = list(dict.fromkeys(cid.strip() for cid in item.cited_article_ids if cid.strip()))
                bullets_state.append(
                    {
                        "text": item.text.strip(),
                        "original_text": item.text.strip(),
                        "cited_article_ids": cited_ids,
                        "rewrite_attempts": 0,
                        "needs_check": True,
                        "claim_check": None,
                        "dropped": False,
                        "drop_reason": "",
                    }
                )

            return {
                "step_count": step,
                "has_coverage": True,
                "coverage_note": draft.coverage_note,
                "draft_bullets": bullets_state,
            }

        # ------------------------------------------------------------------
        # Node 5: verify_bullets (parallelized across independent bullets)
        # ------------------------------------------------------------------
        def verify_bullets(state: BriefingState) -> BriefingState:
            step, limit_hit = _check_step_limit(state, "verify_bullets")
            if limit_hit:
                return {"step_count": step, "limit_hit": limit_hit}

            fetched = dict(state.get("fetched_articles", {}))
            bullets = [dict(b) for b in state.get("draft_bullets", [])]
            new_limit_hit: str | None = state.get("limit_hit")

            # 1. Resolve any un-fetched cited articles and prepare verification tasks
            tasks: list[tuple[dict[str, Any], str, list[str]]] = []
            for bullet in bullets:
                if bullet.get("dropped") or not bullet.get("needs_check", False):
                    continue

                cited_ids: list[str] = list(bullet.get("cited_article_ids", []))
                missing_ids = [cid for cid in cited_ids if cid not in fetched]
                for mid in missing_ids:
                    try:
                        art = toolkit.get_article(mid)
                        if art is not None:
                            fetched[mid] = art.model_dump()
                    except ToolLimitExceededError as exc:
                        new_limit_hit = str(exc)
                        break

                valid_ids = [cid for cid in cited_ids if cid in fetched]
                if not valid_ids:
                    check = ClaimCheckResult(
                        label="unsupported",
                        supported=False,
                        confidence=1.0,
                        evidence_sentences=[],
                        rationale=f"Cited article ID(s) not found in archive: {cited_ids}",
                    )
                    bullet["claim_check"] = check.model_dump()
                    bullet["needs_check"] = False
                    bullet["dropped"] = True
                    bullet["drop_reason"] = "Invalid or non-existent article citation."
                    continue

                bullet["cited_article_ids"] = valid_ids
                combined_doc = "\n\n".join(
                    f"[{cid}]\n{fetched[cid]['text']}" for cid in valid_ids
                )
                tasks.append((bullet, combined_doc, valid_ids))

            # 2. Verify all pending bullets concurrently via ThreadPoolExecutor
            def _verify_one(
                item: tuple[dict[str, Any], str, list[str]]
            ) -> tuple[dict[str, Any], ClaimCheckResult | None, Exception | None]:
                bul, doc_text, v_ids = item
                try:
                    res = toolkit.check_claim(
                        doc=doc_text,
                        claim=bul["text"],
                        cited_article_ids=v_ids,
                    )
                    return bul, res, None
                except (ToolLimitExceededError, BudgetExceededError) as exc:
                    return bul, None, exc

            if tasks:
                max_workers = min(5, len(tasks))
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    outcomes = list(pool.map(_verify_one, tasks))

                for bullet, check, err in outcomes:
                    if err is not None or check is None:
                        new_limit_hit = str(err)
                        bullet["claim_check"] = ClaimCheckResult(
                            label="unsupported",
                            supported=False,
                            confidence=0.0,
                            evidence_sentences=[],
                            rationale=f"Verification skipped because guardrail fired: {err}",
                        ).model_dump()
                        bullet["needs_check"] = False
                        bullet["dropped"] = True
                        bullet["drop_reason"] = f"Dropped unverified due to limit: {err}"
                        continue

                    bullet["claim_check"] = check.model_dump()
                    bullet["needs_check"] = False
                    if (
                        not check.supported
                        and bullet["rewrite_attempts"] >= limits.max_rewrites_per_bullet
                    ):
                        bullet["dropped"] = True
                        bullet["drop_reason"] = (
                            f"Still unsupported after {bullet['rewrite_attempts']} rewrite attempt: "
                            f"{check.rationale}"
                        )

            return {
                "step_count": step,
                "fetched_articles": fetched,
                "draft_bullets": bullets,
                "limit_hit": new_limit_hit,
            }

        # ------------------------------------------------------------------
        # Node 6: rewrite_unsupported (bounded to max 1 attempt per bullet)
        # ------------------------------------------------------------------
        def rewrite_unsupported(state: BriefingState) -> BriefingState:
            step, limit_hit = _check_step_limit(state, "rewrite_unsupported")
            if limit_hit:
                return {"step_count": step, "limit_hit": limit_hit}

            fetched = state.get("fetched_articles", {})
            lang = state.get("language", "en")
            bullets = [dict(b) for b in state.get("draft_bullets", [])]
            new_limit_hit: str | None = state.get("limit_hit")

            rw_tasks: list[tuple[dict[str, Any], str]] = []
            for bullet in bullets:
                if bullet.get("dropped"):
                    continue
                check_dict = bullet.get("claim_check") or {}
                if check_dict.get("supported", False):
                    continue
                if bullet["rewrite_attempts"] >= limits.max_rewrites_per_bullet:
                    bullet["dropped"] = True
                    bullet["drop_reason"] = (
                        f"Unsupported and rewrite limit ({limits.max_rewrites_per_bullet}) reached."
                    )
                    continue

                valid_ids = [cid for cid in bullet["cited_article_ids"] if cid in fetched]
                combined_doc = "\n\n".join(
                    f"[{cid}]\n{fetched[cid]['text'][:4000]}" for cid in valid_ids
                )
                user_prompt = (
                    f"Newsroom request: {state['request']}\n"
                    f"Original bullet: {bullet['text']}\n"
                    f"Fact-checker verdict: unsupported\n"
                    f"Fact-checker rationale: {check_dict.get('rationale', '')}\n\n"
                    f"<SOURCE_DOCUMENT>\n{combined_doc}\n</SOURCE_DOCUMENT>\n\n"
                    "Rewrite this bullet so EVERY fact is strictly supported by <SOURCE_DOCUMENT>, "
                    "or set can_support=false if it cannot be grounded."
                )
                rw_tasks.append((bullet, user_prompt))

            def _rewrite_one(
                item: tuple[dict[str, Any], str]
            ) -> tuple[dict[str, Any], RewriteResponse | None, Exception | None]:
                bul, prompt_text = item
                try:
                    res = llm_client.complete_json(
                        model=planner_model,
                        system_prompt=_rewrite_system_prompt(lang),
                        user_prompt=prompt_text,
                        response_model=RewriteResponse,
                        purpose="rewrite_bullet",
                        ledger=ledger,
                        max_cost_usd=limits.max_cost_usd,
                        temperature=0.0,
                        max_tokens=350,
                    )
                    return bul, res, None
                except BudgetExceededError as exc:
                    return bul, None, exc

            if rw_tasks:
                max_workers = min(5, len(rw_tasks))
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    outcomes = list(pool.map(_rewrite_one, rw_tasks))

                for bullet, rw, err in outcomes:
                    if err is not None or rw is None:
                        new_limit_hit = str(err)
                        bullet["dropped"] = True
                        bullet["drop_reason"] = f"Dropped during rewrite due to cost limit: {err}"
                        continue

                    bullet["rewrite_attempts"] += 1
                    if rw.can_support and rw.rewritten_text.strip():
                        bullet["text"] = rw.rewritten_text.strip()
                        bullet["needs_check"] = True
                    else:
                        bullet["dropped"] = True
                        bullet["drop_reason"] = (
                            rw.reason.strip()
                            or "Editor determined claim could not be strictly grounded in cited source."
                        )

            return {
                "step_count": step,
                "draft_bullets": bullets,
                "limit_hit": new_limit_hit,
            }

        # ------------------------------------------------------------------
        # Node 7: finalize
        # ------------------------------------------------------------------
        def finalize(state: BriefingState) -> BriefingState:
            step = int(state.get("step_count", 0)) + 1
            fetched = state.get("fetched_articles", {})
            bullets_raw = state.get("draft_bullets", [])
            limit_hit = state.get("limit_hit")

            verified_bullets: list[VerifiedBullet] = []
            dropped_bullets: list[DroppedBullet] = []
            used_source_ids: list[str] = []

            for b in bullets_raw:
                check_data = b.get("claim_check")
                check_obj = (
                    ClaimCheckResult.model_validate(check_data)
                    if check_data
                    else ClaimCheckResult(
                        label="unsupported",
                        supported=False,
                        confidence=0.0,
                        evidence_sentences=[],
                        rationale="Not verified before termination.",
                    )
                )
                cited = list(b.get("cited_article_ids", []))
                if not b.get("dropped") and check_obj.supported:
                    was_rewritten = b.get("rewrite_attempts", 0) > 0
                    verified_bullets.append(
                        VerifiedBullet(
                            text=b["text"],
                            cited_article_ids=cited,
                            was_rewritten=was_rewritten,
                            original_text=b["original_text"] if was_rewritten else None,
                            claim_check=check_obj,
                        )
                    )
                    used_source_ids.extend(cited)
                else:
                    was_rewritten = b.get("rewrite_attempts", 0) > 0
                    dropped_bullets.append(
                        DroppedBullet(
                            original_text=b.get("original_text", b.get("text", "")),
                            rewritten_text=b["text"] if was_rewritten else None,
                            cited_article_ids=cited,
                            reason=b.get("drop_reason")
                            or check_obj.rationale
                            or "Failed claim verification.",
                            claim_check=check_obj,
                        )
                    )
                    used_source_ids.extend(cited)

            unique_source_ids = list(dict.fromkeys(used_source_ids))
            sources: list[CitedSourceSummary] = []
            for sid in unique_source_ids:
                art = fetched.get(sid)
                if art is not None:
                    clean_text = " ".join(art["text"].split())
                    sources.append(
                        CitedSourceSummary(
                            article_id=sid,
                            predicted_topic=art.get("predicted_topic") or art["true_label"],
                            split=art["split"],
                            excerpt=clean_text[:280] + ("..." if len(clean_text) > 280 else ""),
                        )
                    )

            has_coverage = bool(state.get("has_coverage", False))
            coverage_note = state.get("coverage_note", "").strip()

            if limit_hit and not verified_bullets:
                status: Literal[
                    "completed", "partial_coverage", "insufficient_coverage", "budget_exceeded"
                ] = "budget_exceeded"
                if not coverage_note:
                    coverage_note = f"Stopped early because an execution limit was reached: {limit_hit}"
            elif not has_coverage or (not verified_bullets and not dropped_bullets):
                status = "insufficient_coverage"
                if not coverage_note:
                    coverage_note = (
                        "The 10kGNAD archive (derStandard, 2015-2016) does not contain "
                        "sufficient coverage to answer this request without relying on outside memory."
                    )
            elif len(verified_bullets) == 0:
                status = "insufficient_coverage"
                coverage_note = (
                    "All drafted bullets failed claim verification against the cited archive "
                    "articles and were dropped."
                )
            elif len(verified_bullets) < 3:
                status = "partial_coverage"
                if not coverage_note:
                    coverage_note = (
                        f"Only {len(verified_bullets)} bullet(s) passed verification against the archive."
                    )
            else:
                status = "completed"
                if not coverage_note:
                    coverage_note = (
                        f"Verified {len(verified_bullets)} grounded bullets from the archive."
                    )

            total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
            trace = ExecutionTrace(
                mode="openrouter" if llm_client.mode == "openrouter" else "offline_mock",
                planner_model=planner_model,
                checker_model=checker_model,
                total_steps=step,
                total_tool_calls=len(toolkit.tool_calls),
                prompt_tokens=ledger.prompt_tokens,
                completion_tokens=ledger.completion_tokens,
                total_tokens=ledger.total_tokens,
                total_cost_usd=round(ledger.total_cost_usd, 6),
                latency_ms=total_latency_ms,
                limits=limits,
                limit_hit=limit_hit,
                tool_calls=toolkit.tool_calls,
            )

            output = BriefingOutput(
                request=state["request"],
                language=state.get("language", "en"),
                status=status,
                coverage_note=coverage_note,
                predicted_topic=state.get("predicted_topic"),
                topic_confidence=state.get("topic_confidence"),
                search_queries=state.get("search_queries", []),
                bullets=verified_bullets,
                dropped_bullets=dropped_bullets,
                sources=sources,
                trace=trace,
            )
            return {"step_count": step, "final_output": output.model_dump()}

        # ------------------------------------------------------------------
        # Conditional Routing Functions
        # ------------------------------------------------------------------
        def after_plan(state: BriefingState) -> str:
            return "finalize" if state.get("limit_hit") else "retrieve_archive"

        def after_retrieve(state: BriefingState) -> str:
            if state.get("limit_hit") or not state.get("has_coverage", False):
                return "finalize"
            return "fetch_sources"

        def after_fetch(state: BriefingState) -> str:
            if state.get("limit_hit") or not state.get("fetched_articles"):
                return "finalize"
            return "draft_briefing"

        def after_draft(state: BriefingState) -> str:
            if (
                state.get("limit_hit")
                or not state.get("has_coverage", False)
                or not state.get("draft_bullets")
            ):
                return "finalize"
            return "verify_bullets"

        def after_verify(state: BriefingState) -> str:
            if state.get("limit_hit"):
                return "finalize"
            # Need at least 2 steps left (rewrite + re-verify) plus finalize
            if int(state.get("step_count", 0)) >= limits.max_steps - 2:
                return "finalize"
            needs_rewrite = any(
                (not b.get("dropped"))
                and (not (b.get("claim_check") or {}).get("supported", False))
                and b.get("rewrite_attempts", 0) < limits.max_rewrites_per_bullet
                for b in state.get("draft_bullets", [])
            )
            return "rewrite_unsupported" if needs_rewrite else "finalize"

        def after_rewrite(state: BriefingState) -> str:
            if state.get("limit_hit"):
                return "finalize"
            has_unchecked = any(
                (not b.get("dropped")) and b.get("needs_check", False)
                for b in state.get("draft_bullets", [])
            )
            return "verify_bullets" if has_unchecked else "finalize"

        # Assemble LangGraph StateGraph
        builder: StateGraph = StateGraph(BriefingState)
        builder.add_node("route_and_plan", route_and_plan)
        builder.add_node("retrieve_archive", retrieve_archive)
        builder.add_node("fetch_sources", fetch_sources)
        builder.add_node("draft_briefing", draft_briefing)
        builder.add_node("verify_bullets", verify_bullets)
        builder.add_node("rewrite_unsupported", rewrite_unsupported)
        builder.add_node("finalize", finalize)

        builder.add_edge(START, "route_and_plan")
        builder.add_conditional_edges(
            "route_and_plan",
            after_plan,
            {"retrieve_archive": "retrieve_archive", "finalize": "finalize"},
        )
        builder.add_conditional_edges(
            "retrieve_archive",
            after_retrieve,
            {"fetch_sources": "fetch_sources", "finalize": "finalize"},
        )
        builder.add_conditional_edges(
            "fetch_sources",
            after_fetch,
            {"draft_briefing": "draft_briefing", "finalize": "finalize"},
        )
        builder.add_conditional_edges(
            "draft_briefing",
            after_draft,
            {"verify_bullets": "verify_bullets", "finalize": "finalize"},
        )
        builder.add_conditional_edges(
            "verify_bullets",
            after_verify,
            {"rewrite_unsupported": "rewrite_unsupported", "finalize": "finalize"},
        )
        builder.add_conditional_edges(
            "rewrite_unsupported",
            after_rewrite,
            {"verify_bullets": "verify_bullets", "finalize": "finalize"},
        )
        builder.add_edge("finalize", END)

        return builder.compile()
