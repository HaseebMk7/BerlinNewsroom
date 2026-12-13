"""Tests for Part 1 topic classifier, bootstrap CI math, and tool interface."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from sourcera_briefing.part1_classifier import (
    TopicClassifier,
    bootstrap_metric_ci,
    build_baseline_pipeline,
    paired_bootstrap_diff,
)


def test_bootstrap_ci_bounds_and_determinism() -> None:
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0] * 10)
    y_pred = np.array([0, 1, 2, 0, 1, 1, 0, 1, 2, 2] * 10)

    ci1 = bootstrap_metric_ci(y_true, y_pred, accuracy_score, n_bootstrap=300, seed=42)
    ci2 = bootstrap_metric_ci(y_true, y_pred, accuracy_score, n_bootstrap=300, seed=42)

    assert ci1 == ci2
    assert 0.0 <= ci1["ci_95_low"] <= ci1["estimate"] <= ci1["ci_95_high"] <= 1.0


def test_paired_bootstrap_detects_improvement() -> None:
    y_true = np.array([0, 1, 2] * 40)
    pred_weak = np.array([0, 0, 0] * 40)
    pred_strong = np.array([0, 1, 2] * 40)

    diff = paired_bootstrap_diff(
        y_true,
        pred_weak,
        pred_strong,
        lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0),
        n_bootstrap=300,
        seed=42,
    )
    assert diff["delta"] > 0.5
    assert diff["ci_95_low"] > 0.4
    assert diff["p_value_one_sided"] == 0.0


def test_topic_classifier_tool_contract() -> None:
    texts = [
        "Bundesliga Fußball Rapid Wien gewinnt gegen Salzburg im Stadion",
        "Sport Skifahren Weltcup Abfahrt Medaille Sieg",
        "Börse Aktien Wirtschaft Bank Konjunktur Umsatz Milliarden Euro",
        "Unternehmen Konzern Finanzen Banken Krise Wirtschaft",
        "Software Smartphone Internet Datenschutz App Computer Tech",
        "Apple Google Sicherheitslücke Update Betriebssystem Web",
    ] * 4
    labels = [0, 0, 1, 1, 2, 2] * 4
    label_names = ["Sport", "Wirtschaft", "Web"]

    pipe = build_baseline_pipeline(seed=42)
    pipe.fit(texts, labels)
    clf = TopicClassifier(pipeline=pipe, label_names=label_names)

    pred = clf.predict("Fußball Spiel Rapid Wien Stadion", top_k=3)
    assert pred.predicted_topic == "Sport"
    assert 0.0 <= pred.confidence <= 1.0
    assert len(pred.top_topics) == 3
    assert abs(sum(t.probability for t in pred.top_topics) - 1.0) < 0.02

    # Empty input handled safely
    empty_pred = clf.predict("", top_k=2)
    assert empty_pred.predicted_topic in label_names
    assert len(empty_pred.top_topics) == 2
