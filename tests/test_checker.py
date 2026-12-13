"""Tests for claim-checker evaluation metrics and trivial baselines."""

from __future__ import annotations

from sourcera_briefing.eval_checker import (
    compute_checker_metrics,
    predict_lexical_overlap_baseline,
    predict_majority_baseline,
)


def test_checker_metrics_highlight_hallucination_leakage() -> None:
    # 8 supported (1), 2 unsupported (0)
    y_true = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]

    # Majority baseline always predicts 1 -> 80% raw accuracy, 0% unsupported recall.
    y_maj = [1] * 10
    m_maj = compute_checker_metrics(y_true, y_maj)
    assert m_maj["accuracy"] == 0.8
    assert m_maj["unsupported_recall_tnr"] == 0.0
    assert m_maj["hallucination_leak_rate_fpr"] == 1.0
    assert m_maj["balanced_accuracy"] == 0.5

    # Strong checker catches both unsupported claims with 1 false alarm
    y_good = [1, 1, 1, 1, 1, 1, 1, 0, 0, 0]
    m_good = compute_checker_metrics(y_true, y_good)
    assert m_good["unsupported_recall_tnr"] == 1.0
    assert m_good["supported_precision"] == 1.0
    assert m_good["hallucination_leak_rate_fpr"] == 0.0
    assert m_good["balanced_accuracy"] > 0.9


def test_trivial_baselines_behaviour() -> None:
    samples = [
        {
            "doc": "Volkswagen admitted installing software to cheat emissions tests in 2015.",
            "claim": "Volkswagen admitted installing software to cheat emissions tests.",
            "label": 1,
        },
        {
            "doc": "Volkswagen admitted installing software to cheat emissions tests in 2015.",
            "claim": "NASA launched a new Mars rover from Florida in December.",
            "label": 0,
        },
    ]
    assert predict_majority_baseline(samples) == [1, 1]
    assert predict_lexical_overlap_baseline(samples, threshold=0.65) == [1, 0]
