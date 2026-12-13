# 10kGNAD Wire Router & Grounded Briefing Agent

Submission for the Sourcera AI Engineer take-home. Built on `community-datasets/gnad10` (10,273 German *derStandard* articles from 2015-2016 across 9 desks) and evaluated on `lytang/LLM-AggreFact` (`AggreFact-CNN`).

## How to Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install --no-deps -e .
cp .env.example .env   # set OPENROUTER_API_KEY and HF_TOKEN (accept lytang/LLM-AggreFact terms on HF)

python run_all.py all  # runs Part 1, Part 2 (6 briefings), and 100-claim AggreFact evaluation
```

Individual commands (`pytest -v` runs 13 unit/guardrail tests; `--offline` runs zero-cost dry runs):
```bash
python run_all.py part1
python run_all.py part2 --language en
python run_all.py eval-checker
```

## Agent Graph & State Design

**Why LangGraph:** A typed `StateGraph` lets us make claim verification a mandatory graph transition rather than an optional ReAct tool call an LLM might skip, while bounding the rewrite cycle to at most one pass per bullet.

```text
[START]
   |
   v
[route_and_plan] ----> classify_topic(request) + plan 2-3 German search queries
   |
   v
[retrieve_archive] --> hybrid BM25 + Word/Char TF-IDF (RRF) + optional topic filter
   |---- (0 hits / below relevance threshold / limit hit) ----------------------+
   v                                                                            |
[fetch_sources] -----> get_article(id) for top candidate articles               |
   |                                                                            |
   v                                                                            |
[draft_briefing] ----> check corpus coverage; draft 3-5 cited English bullets   |
   |---- (has_coverage == False / 0 bullets / limit hit) -----------------------+
   v                                                                            |
[verify_bullets] <---+ deterministic check_claim(cited_docs, bullet) per bullet |
   |                 |                                                          |
   | (unsupported & rewrite_attempts == 0 & within step/tool/cost limits)       |
   +--> [rewrite_unsupported] (narrow strictly to cited text or mark dropped) --+
   |                                                                            |
   v (all verified or 1 rewrite exhausted)                                      v
[finalize] ----------> move failed claims to dropped_bullets, attach trace, validate Pydantic
   |
   v
 [END]
```

```mermaid
flowchart LR
    S([START]) --> P[route_and_plan]
    P --> R[retrieve_archive]
    R -->|covered| F[fetch_sources]
    R -->|no coverage / limit| Z[finalize]
    F --> D[draft_briefing]
    D -->|bullets drafted| V[verify_bullets]
    D -->|insufficient coverage| Z
    V -->|unsupported & rewrites=0| W[rewrite_unsupported]
    W -->|re-check| V
    V -->|verified or limit/drop| Z
    Z --> E([END])
```

- **State (`BriefingState`):** `request`, `language`, `step_count`, `predicted_topic`, `topic_confidence`, `search_queries`, `use_topic_filter`, `search_hits`, `fetched_articles`, `has_coverage`, `coverage_note`, `draft_bullets` (tracks `original_text`, `text`, `cited_article_ids`, `rewrite_attempts`, `needs_check`, `claim_check`, `dropped`), `limit_hit`, `final_output`.
- **Parallel verification & enforced limits:** `verify_bullets` and `rewrite_unsupported` run independent bullet checks concurrently via `ThreadPoolExecutor` with thread-safe locks on `UsageLedger` (`max_cost_usd=0.25`) and `BriefingToolkit` (`max_tool_calls=24`), cutting end-to-end latency >2x without relaxing `max_steps=14`, `max_rewrites_per_bullet=1`, or the Pydantic `BriefingOutput.bullets` validator.

## Results

### Part 1: Topic Classifier (`gnad10` Test Split Only, `n = 1,028`)

`LinearSVC` regularization `C in {0.3, 0.7, 1.5}` was selected strictly via 3-fold stratified CV on `train` (`n = 9,245`, selecting `C = 1.5`, train CV macro-F1 `0.8649`). Held-out `test` (`n = 1,028`) was evaluated once with 2,000 bootstrap resamples (`seed = 42`; full JSON in `outputs/part1_metrics.json`):

| Model | Test Macro-F1 (95% CI) | Test Accuracy (95% CI) | Train Time |
| :--- | :---: | :---: | :---: |
| **Baseline:** Word unigram TF-IDF (30k) + LogisticRegression | `0.8568` `[0.8316, 0.8795]` | `0.8560` `[0.8327, 0.8784]` | 13.0s |
| **Improved:** Word `(1,2)` + `char_wb (3,4)` sublinear TF-IDF + balanced Calibrated `LinearSVC` | **`0.8950`** `[0.8744, 0.9138]` | **`0.8940`** `[0.8745, 0.9125]` | 91.4s |
| **Paired bootstrap delta (Improved - Baseline)** | **`+0.0382`** `[+0.0190, +0.0571]`, `p < 0.0005` | **`+0.0379`** `[+0.0204, +0.0545]`, `p < 0.0005` | - |

Per-class test F1 (Improved vs. Baseline): `Sport` **0.9917** (0.9702), `Web` **0.9231** (0.8895), `Wissenschaft` **0.9231** (0.8929), `Etat` **0.8819** (0.7748), `Inland` **0.8800** (0.8416), `International` **0.8729** (0.8522), `Wirtschaft` **0.8720** (0.8446), `Kultur` **0.8649** (0.8627), `Panorama` **0.8455** (0.7824). Subword character n-grams and class balancing helped most on smaller or overlapping desks (`Etat` +10.7 F1, `Panorama` +6.3 F1).

### Checker Evaluation: `lytang/LLM-AggreFact` (`AggreFact-CNN`, `n = 100`, `seed = 42`)

Evaluated zero-shot (`evaluation-only` licence respected) on `cnn.shuffle(seed=42).select(range(100))` (**92 supported**, **8 unsupported**). Because 92% of claims are supported, raw accuracy hides missed hallucinations: an "always supported" dummy gets `92.0%` accuracy while leaking 100% of unsupported claims. For a newsroom editor, the key metrics are **Unsupported Recall / TNR** (hallucinations caught), **Supported Precision** (reliability of an approved claim), **Balanced Accuracy**, and **Macro-F1** (`outputs/checker_eval.json`):

| Method | Balanced Acc | Unsupported Recall (TNR) | Supported Precision | Unsupported F1 | Macro-F1 | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 1: Always `"supported"` | `0.5000` | `0.0000` (0/8) | `0.9200` | `0.0000` | `0.4792` | `0.9200` |
| Baseline 2: Lexical overlap (`>= 0.65`) | `0.5000` | `0.0000` (0/8) | `0.9200` | `0.0000` | `0.4792` | `0.9200` |
| `check_claim` v1 (`label`-first schema, dropped) | `0.6250` | `0.2500` (2/8) | `0.9388` | `0.4000` | `0.6842` | `0.9400` |
| **`check_claim` final** (`evidence`+`rationale` first, `gpt-4o-mini`) | **`0.8016`** | **`0.6250` (5/8)** | **`0.9677`** | **`0.6667`** | **`0.8198`** | **`0.9500`** |

Confusion matrix (`check_claim` final): `TP=90`, `TN=5`, `FP=3`, `FN=2`.

### Hand Check of 10 Bullets Against Archive Sources

Audited 10 returned bullets across Requests #1-#3 word-for-word against full German articles (Request #4 properly returned 0 bullets with `insufficient_coverage` for ChatGPT; full side-by-side quotes in `outputs/hand_audit.json`):
- **Initial drafts before checker:** **5 / 10** strictly right; **5 / 10** had factual distortions, swapped numbers, or overgeneralizations.
- **Caught by `check_claim`:** **4 / 5** flawed drafts caught and repaired on single-shot rewrite (`gnad-00036`: fixed swapped payer/payee between Austria's `1.23B EUR` payment to BayernLB and BayernLB's `1.3B EUR` repayment to Bavaria; `gnad-08600`: downgraded `"Erwin Pröll was a prominent candidate"` to Hermann Schützenhöfer urging a potential candidacy ahead of an ÖVP board decision; `gnad-05331`: replaced vague `"record ratings during debates"` with exact `+2.8pp` ORF / `+7.2pp` Puls 4 / `382,000` *Elefantenrunde* figures; `gnad-00151`: corrected Vienna tourist poster survey framed as voter `"public sentiment"`). In Request #2, the checker also caught and dropped 1 unsupported FMA liquidation detail.
- **Final returned bullets strictly right:** **9 / 10** (1 missed citation-omission error detailed below).

## Cost & Latency per Briefing

Model: `openai/gpt-4o-mini` via OpenRouter (`temperature=0.0`, concurrent `check_claim` threads). Full outputs & traces in `outputs/briefings.json`:

| # | Request | Status | Desk (Conf) | Kept (Rew) | Dropped | Steps / Tools | Tokens | Cost | Latency |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | *VW-Abgasskandal: Was ist passiert und was bedeutet es für Österreich?* | `completed` | `Etat` (0.47) | 5 (0) | 0 | 6 / 16 | 15,024 | `$0.00215` | **7.9s** |
| 2 | *Hypo Alpe Adria und Heta: Wie ist der Stand der Abwicklung?* | `completed` | `Wirtschaft` (0.86) | 4 (1) | 1 | 8 / 18 | 22,086 | `$0.00373` | 14.5s |
| 3 | *Bundespräsidentenwahl: Wer sind die Kandidaten und wie verlief die Wahl?* | `completed` | `Inland` (0.55) | 5 (3) | 0 | 8 / 19 | 16,802 | `$0.00324` | 15.3s |
| 4 | *Wie hat ChatGPT die Arbeit in Redaktionen verändert?* | `insufficient_coverage` | `Etat` (0.81) | 0 (0) | 0 | 5 / 11 | 4,171 | `$0.00060` | **2.6s** |
| 5 | *(Custom) TTIP und CETA: Welche Kritik gibt es in Österreich...?* | `completed` | `Wirtschaft` (0.82) | 5 (2) | 0 | 8 / 18 | 19,722 | `$0.00334` | 13.5s |
| 6 | *(Custom) Apple und FBI: Worum geht es beim Streit um die iPhone-Entsperrung?* | `completed` | `Web` (0.94) | 5 (2) | 0 | 8 / 18 | 16,165 | `$0.00303` | 12.7s |
| - | **6-Briefing Total / Mean** | - | - | **24 (8)** | **1** | - | **93,970** | **`$0.01610` (`$0.00268` avg)** | **11.1s avg** |

- **100-claim AggreFact evaluation:** `$0.03456` (`$0.00035`/claim, `2.87s` median latency).
- **Total OpenRouter spend across all runs & ablations:** **`$0.1211` of `$5.00`** (`$4.88` remaining). Re-running `all` costs `~$0.051`.

## Where the Agent Fails (Concrete Example)

1. **Citation omission + parametric-memory blind spot in `check_claim` (`Request #1, Bullet #1`, citing `['gnad-00828', 'gnad-07681']`):** The bullet states *"Volkswagen admitted to manipulating emissions tests in diesel vehicles, affecting approximately 11 million cars worldwide, which has led to significant corporate upheaval, including the resignation of CEO Martin Winterkorn."* Both cited articles confirm software manipulation and Winterkorn losing his CEO post, **but neither `gnad-00828` nor `gnad-07681` mentions the `11 million` figure**—that number came from a *third* retrieved article in the drafting prompt (`gnad-09164`: *"weltweit elf Millionen Diesel-Fahrzeuge"*), which the drafter forgot to include in `cited_article_ids`. Because "11 million VW diesel cars" is well-known historical knowledge in `gpt-4o-mini`'s weights, `check_claim` passed the bullet instead of flagging the missing number. A deterministic Python numeric check flagging numbers in a bullet absent from its cited texts would catch this cheaply.
2. **Editorial salience in lexical retrieval (`Request #3, Bullet #5`, `gnad-00151`):** After rewrite, the bullet accurately summarizes a *derStandard* street survey asking Vienna tourists about campaign posters, but lexical retrieval ranked it alongside core election-outcome stories because `"Bundespräsidentenwahl"` and `"Kandidaten"` appear repeatedly.

## Tried & Dropped, and One More Week

- **Tried and dropped:**
  - *`label`-first JSON schema in `ClaimCheckResult`:* Putting `label` first caused `gpt-4o-mini` to emit `"supported"` before reasoning (`rationale=""`), catching only `2/8` (`25%`) unsupported AggreFact claims (`0.6250` Balanced Accuracy). Moving `evidence_sentences` and `rationale` ahead of `label` raised Unsupported Recall to `62.5%` (`5/8`) and Balanced Accuracy to `0.8016`.
  - *`char_wb (3,5)` (100k features) + 5-fold grid search:* Over 3 minutes on CPU; `char_wb (3,4)` (60k) + single-vectorization 3-fold CV cut runtime while reaching `0.8950` test Macro-F1.
  - *Sequential `check_claim` loop:* Checking 5 bullets one-by-one averaged `23.3s` per briefing; moving to a locked `ThreadPoolExecutor` cut average briefing latency to **`11.1s`** (`7.9s` when no rewrites are needed) at identical token cost.
- **With one more week:** (1) Add multilingual dense retrieval (`multilingual-e5-small` / `bge-m3`) + cross-encoder reranking for editorial salience and timeline coverage; (2) split bullets into atomic sub-claims before `check_claim` and explicitly verify modality/subjunctive mood (*"wäre"* vs *"war"*); (3) tag satire/vox-pop/opinion pieces at index time so news briefings prioritize hard reporting; (4) evaluate an asymmetric setup pairing a fast drafter (`gpt-4o-mini`) with a stronger reasoning model (`gpt-4.1-mini` or `claude-sonnet`) solely on `check_claim`.

## AI Tools Used & Time Taken

- **AI tools:** Used an AI coding assistant (Gemini) for scaffolding LangGraph/Pydantic boilerplate, CLI formatting, and unit tests. Checked every output by enforcing strict train/test isolation in code, running a 13-test `pytest` suite covering guardrails and schema invariants, evaluating `check_claim` on `AggreFact-CNN`, and manually reading the cited German *derStandard* articles against 10 generated bullets.
- **Time taken:** ~2 hours (Part 1 ~30 min, Part 2 agent + retriever ~55 min, AggreFact eval + manual audit ~20 min, README ~15 min).
