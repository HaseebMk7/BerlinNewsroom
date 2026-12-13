"""Evaluate `check_claim` on 100 human-labelled news claims from lytang/LLM-AggreFact.

Licence compliance:
lytang/LLM-AggreFact is strictly evaluation-only. We never train, fine-tune, or fit
thresholds on it. We evaluate `check_claim` zero-shot against two trivial baselines
using metrics chosen specifically for newsroom editorial risk.
"""

from __future__ import annotations

import re
import time
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from tqdm import tqdm

from sourcera_briefing.checker import check_claim
from sourcera_briefing.config import Settings, get_settings
from sourcera_briefing.data import load_aggrefact_cnn_sample, save_json
from sourcera_briefing.llm_client import (
    LLMClientProtocol,
    OfflineMockLLMClient,
    OpenRouterClient,
    UsageLedger,
)

CHECKER_EVAL_FILENAME = "checker_eval.json"

_EN_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "with", "from", "this", "have", "were", "been",
        "was", "are", "not", "but", "had", "has", "its", "their", "they", "them",
        "she", "his", "her", "who", "which", "what", "when", "where", "will", "would",
        "into", "about", "after", "before", "over", "under", "more", "than", "also",
        "said", "says",
    }
)
_WORD_RE = re.compile(r"[a-zA-Z0-9]{3,}")


def compute_checker_metrics(
    y_true: list[int],
    y_pred: list[int],
) -> dict[str, Any]:
    """Compute newsroom-focused verification metrics.

    Labels: 1 = supported, 0 = unsupported (hallucinated / unfaithful).
    For an editor relying on a claim checker, letting an unsupported claim pass (FP)
    is the highest-severity error, so we highlight:
      - unsupported_recall (Specificity / TNR): % of unsupported claims caught
      - supported_precision: % of green-lit claims that are truly supported
      - balanced_accuracy: unweighted mean of supported recall and unsupported recall
      - macro_f1 and per-class F1
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)

    tp = int(np.sum((yt == 1) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))  # unsupported claim marked supported
    fn = int(np.sum((yt == 1) & (yp == 0)))  # supported claim flagged unsupported

    supported_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    supported_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    unsupported_precision = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    unsupported_recall = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    hallucination_leak_rate = fp / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "n_samples": int(len(yt)),
        "n_supported_true": int(np.sum(yt == 1)),
        "n_unsupported_true": int(np.sum(yt == 0)),
        "balanced_accuracy": round(float(balanced_accuracy_score(yt, yp)), 4),
        "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "unsupported_recall_tnr": round(float(unsupported_recall), 4),
        "unsupported_precision": round(float(unsupported_precision), 4),
        "unsupported_f1": round(
            float(f1_score(yt, yp, pos_label=0, zero_division=0)), 4
        ),
        "supported_precision": round(float(supported_precision), 4),
        "supported_recall_tpr": round(float(supported_recall), 4),
        "supported_f1": round(
            float(f1_score(yt, yp, pos_label=1, zero_division=0)), 4
        ),
        "hallucination_leak_rate_fpr": round(float(hallucination_leak_rate), 4),
        "confusion_matrix": {
            "tp_supported_correct": tp,
            "tn_unsupported_caught": tn,
            "fp_unsupported_leaked": fp,
            "fn_supported_false_alarm": fn,
        },
    }


def predict_majority_baseline(samples: list[dict[str, Any]]) -> list[int]:
    """Trivial Baseline 1: always predict 1 (supported) — the majority class."""
    return [1 for _ in samples]


def predict_lexical_overlap_baseline(
    samples: list[dict[str, Any]],
    threshold: float = 0.65,
) -> list[int]:
    """Trivial Baseline 2: predict supported if >=65% of claim content words appear in doc."""
    preds: list[int] = []
    for row in samples:
        doc_tokens = {
            t.lower()
            for t in _WORD_RE.findall(row["doc"])
            if t.lower() not in _EN_STOPWORDS
        }
        claim_tokens = {
            t.lower()
            for t in _WORD_RE.findall(row["claim"])
            if t.lower() not in _EN_STOPWORDS
        }
        if not claim_tokens:
            preds.append(0)
            continue
        overlap = len(claim_tokens & doc_tokens) / len(claim_tokens)
        preds.append(1 if overlap >= threshold else 0)
    return preds


def evaluate_checker(
    *,
    samples: list[dict[str, Any]] | None = None,
    n: int = 100,
    seed: int = 42,
    settings: Settings | None = None,
    llm_client: LLMClientProtocol | None = None,
    offline: bool = False,
    max_eval_cost_usd: float = 1.00,
) -> dict[str, Any]:
    """Run check_claim on AggreFact-CNN (n=100, seed=42) and compare against baselines."""
    settings = settings or get_settings()
    settings.ensure_dirs()

    if samples is None:
        samples = load_aggrefact_cnn_sample(n=n, seed=seed, settings=settings)

    if llm_client is None:
        if offline or not settings.openrouter_api_key:
            llm_client = OfflineMockLLMClient()
        else:
            llm_client = OpenRouterClient(settings)

    y_true = [int(r["label"]) for r in samples]

    # Baselines
    maj_preds = predict_majority_baseline(samples)
    lex_preds = predict_lexical_overlap_baseline(samples, threshold=0.65)
    maj_metrics = compute_checker_metrics(y_true, maj_preds)
    lex_metrics = compute_checker_metrics(y_true, lex_preds)

    # Evaluate our check_claim tool
    ledger = UsageLedger()
    checker_preds: list[int] = []
    per_item_results: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    for row in tqdm(samples, desc="Evaluating check_claim on AggreFact-CNN", leave=False):
        t0 = time.perf_counter()
        res = check_claim(
            doc=row["doc"],
            claim=row["claim"],
            llm_client=llm_client,
            model=settings.checker_model,
            ledger=ledger,
            max_cost_usd=max_eval_cost_usd,
        )
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        latencies_ms.append(lat_ms)
        pred_label = 1 if res.supported else 0
        checker_preds.append(pred_label)
        per_item_results.append(
            {
                "index": row["index"],
                "true_label": int(row["label"]),
                "pred_label": pred_label,
                "correct": pred_label == int(row["label"]),
                "confidence": res.confidence,
                "claim": row["claim"],
                "rationale": res.rationale,
                "evidence_sentences": res.evidence_sentences,
                "latency_ms": lat_ms,
            }
        )

    checker_metrics = compute_checker_metrics(y_true, checker_preds)
    false_positives = [
        item for item in per_item_results if item["true_label"] == 0 and item["pred_label"] == 1
    ]
    false_negatives = [
        item for item in per_item_results if item["true_label"] == 1 and item["pred_label"] == 0
    ]

    summary: dict[str, Any] = {
        "dataset": "lytang/LLM-AggreFact (subset=AggreFact-CNN, split=test)",
        "sampling": f"cnn.shuffle(seed={seed}).select(range({len(samples)}))",
        "mode": "openrouter" if llm_client.mode == "openrouter" else "offline_mock",
        "checker_model": settings.checker_model,
        "metric_rationale": (
            "In a newsroom, letting an unsupported claim reach publication (false positive on "
            "'supported') is far costlier than flagging a valid claim for an editor to review. "
            "Because AggreFact-CNN is class-imbalanced (~85-90% supported), raw accuracy hides "
            "missed hallucinations. We therefore prioritize Unsupported Recall (TNR / hallucination "
            "catch rate), Balanced Accuracy, Unsupported F1, and Supported Precision."
        ),
        "baselines": {
            "majority_always_supported": maj_metrics,
            "lexical_overlap_0.65": lex_metrics,
        },
        "check_claim": checker_metrics,
        "efficiency": {
            "prompt_tokens": ledger.prompt_tokens,
            "completion_tokens": ledger.completion_tokens,
            "total_tokens": ledger.total_tokens,
            "total_cost_usd": round(ledger.total_cost_usd, 6),
            "avg_cost_per_claim_usd": round(
                ledger.total_cost_usd / max(1, len(samples)), 6
            ),
            "mean_latency_ms": round(float(np.mean(latencies_ms)), 1)
            if latencies_ms
            else 0.0,
            "p50_latency_ms": round(float(np.median(latencies_ms)), 1)
            if latencies_ms
            else 0.0,
        },
        "error_examples": {
            "false_positives_leaked_unsupported": false_positives[:5],
            "false_negatives_false_alarms": false_negatives[:5],
        },
        "predictions": per_item_results,
    }
    save_json(settings.outputs_dir / CHECKER_EVAL_FILENAME, summary)
    return summary
