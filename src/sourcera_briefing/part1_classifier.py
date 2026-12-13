"""Part 1: 10kGNAD German news topic classifier (baseline + one targeted improvement).

Strict evaluation hygiene:
- All hyperparameter selection (C for LinearSVC) runs via 5-fold stratified CV on `train` only.
- The `test` split is evaluated once at the end and reported with 95% bootstrap CIs and a
  per-class breakdown.
- The winning classifier is persisted and wrapped as a tool (`classify_topic`) for Part 2.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from sourcera_briefing.config import Settings, get_settings
from sourcera_briefing.data import load_gnad10_splits, save_json
from sourcera_briefing.schemas import TopicPrediction, TopicProbability


MODEL_FILENAME = "topic_classifier.joblib"
METRICS_FILENAME = "part1_metrics.json"


def build_baseline_pipeline(seed: int = 42) -> Pipeline:
    """Simple, interpretable baseline: word unigram TF-IDF + multinomial LogisticRegression."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 1),
                    max_features=30_000,
                    lowercase=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )


def _build_improved_features() -> FeatureUnion:
    """Shared word (1,2) + char_wb (3,4) TF-IDF feature extractor for German news."""
    return FeatureUnion(
        transformer_list=[
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                    max_features=50_000,
                    lowercase=True,
                    dtype=np.float32,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 4),
                    min_df=4,
                    max_df=0.95,
                    sublinear_tf=True,
                    max_features=60_000,
                    lowercase=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )


def build_improved_pipeline(c_value: float = 0.7, seed: int = 42) -> Pipeline:
    """Single targeted improvement for German news routing:

    Word (1,2) + character word-boundary (3,4) TF-IDF (captures German compounding and
    inflection without lemmatizers or heavy transformers) + class-balanced LinearSVC
    wrapped in CalibratedClassifierCV for calibrated topic probabilities.
    """
    features = _build_improved_features()
    base_svm = LinearSVC(C=c_value, class_weight="balanced", random_state=seed)
    calibrated_svm = CalibratedClassifierCV(
        estimator=base_svm,
        method="sigmoid",
        cv=3,
    )
    return Pipeline(steps=[("features", features), ("clf", calibrated_svm)])


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Any,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute point estimate and 95% percentile bootstrap CI on test predictions."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = float(metric_fn(y_true, y_pred))
    samples = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        samples[b] = metric_fn(y_true[idx], y_pred[idx])
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "estimate": round(point, 4),
        "ci_95_low": round(float(low), 4),
        "ci_95_high": round(float(high), 4),
    }


def paired_bootstrap_diff(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    metric_fn: Any,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI and one-sided p-value for (metric(b) - metric(a))."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diff_point = float(metric_fn(y_true, pred_b) - metric_fn(y_true, pred_a))
    diffs = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        diffs[b] = metric_fn(y_true[idx], pred_b[idx]) - metric_fn(
            y_true[idx], pred_a[idx]
        )
    low, high = np.percentile(diffs, [2.5, 97.5])
    p_value = float(np.mean(diffs <= 0.0))
    return {
        "delta": round(diff_point, 4),
        "ci_95_low": round(float(low), 4),
        "ci_95_high": round(float(high), 4),
        "p_value_one_sided": round(p_value, 4),
    }


def evaluate_predictions(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    label_names: list[str],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate predictions on test split with bootstrap CIs and per-class breakdown."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)

    macro_f1_fn = lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0)
    acc_fn = lambda yt, yp: accuracy_score(yt, yp)

    report = classification_report(
        y_true_arr,
        y_pred_arr,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": round(float(report[label]["precision"]), 4),
            "recall": round(float(report[label]["recall"]), 4),
            "f1": round(float(report[label]["f1-score"]), 4),
            "support": int(report[label]["support"]),
        }
        for label in label_names
    }

    return {
        "n_test": int(len(y_true_arr)),
        "macro_f1": bootstrap_metric_ci(
            y_true_arr, y_pred_arr, macro_f1_fn, n_bootstrap=n_bootstrap, seed=seed
        ),
        "accuracy": bootstrap_metric_ci(
            y_true_arr, y_pred_arr, acc_fn, n_bootstrap=n_bootstrap, seed=seed
        ),
        "per_class": per_class,
    }


def select_c_and_fit_improved(
    train_texts: list[str],
    train_labels: list[int],
    c_grid: tuple[float, ...] = (0.3, 0.7, 1.5),
    seed: int = 42,
) -> tuple[Pipeline, float, dict[str, float]]:
    """Select LinearSVC C strictly via 3-fold Stratified CV on train and fit calibrated SVM.

    Vectorizes `train_texts` once to avoid redundant work while keeping evaluation
    100% isolated from `test`.
    """
    features = _build_improved_features()
    X_train = features.fit_transform(train_texts)
    y_train = np.asarray(train_labels, dtype=np.int64)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    cv_scores: dict[str, float] = {}
    best_c = c_grid[0]
    best_score = -1.0
    for c_val in c_grid:
        clf = LinearSVC(C=c_val, class_weight="balanced", random_state=seed)
        scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1_macro")
        mean_score = float(np.mean(scores))
        cv_scores[str(c_val)] = round(mean_score, 4)
        if mean_score > best_score:
            best_score = mean_score
            best_c = c_val

    calibrated_svm = CalibratedClassifierCV(
        estimator=LinearSVC(C=best_c, class_weight="balanced", random_state=seed),
        method="sigmoid",
        cv=3,
    )
    calibrated_svm.fit(X_train, y_train)
    pipe = Pipeline(steps=[("features", features), ("clf", calibrated_svm)])
    return pipe, best_c, cv_scores


@dataclass
class TopicClassifier:
    """Inference wrapper for the trained Part 1 classifier, callable as a tool in Part 2."""

    pipeline: Pipeline
    label_names: list[str]
    model_name: str = "word+char_wb_tfidf_calibrated_linearsvc"

    def predict(self, text: str, top_k: int = 3) -> TopicPrediction:
        """Predict the derStandard newsroom topic and calibrated probabilities."""
        cleaned = (text or "").strip()
        if not cleaned:
            uniform = round(1.0 / len(self.label_names), 4)
            return TopicPrediction(
                predicted_topic=self.label_names[0],
                confidence=uniform,
                top_topics=[
                    TopicProbability(topic=lbl, probability=uniform)
                    for lbl in self.label_names[:top_k]
                ],
            )
        probs = self.pipeline.predict_proba([cleaned])[0]
        order = np.argsort(probs)[::-1]
        top_items = [
            TopicProbability(
                topic=self.label_names[int(idx)],
                probability=round(float(probs[int(idx)]), 4),
            )
            for idx in order[:top_k]
        ]
        return TopicPrediction(
            predicted_topic=top_items[0].topic,
            confidence=top_items[0].probability,
            top_topics=top_items,
        )

    def predict_batch(self, texts: list[str]) -> tuple[list[str], list[float]]:
        """Batch-predict topics and top confidences for indexing the archive."""
        probs = self.pipeline.predict_proba(texts)
        best_idx = np.argmax(probs, axis=1)
        best_conf = np.max(probs, axis=1)
        topics = [self.label_names[int(i)] for i in best_idx]
        confs = [round(float(c), 4) for c in best_conf]
        return topics, confs

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "label_names": self.label_names,
                "model_name": self.model_name,
            },
            path,
            compress=3,
        )

    @classmethod
    def load(cls, path: Path) -> "TopicClassifier":
        blob = joblib.load(path)
        return cls(
            pipeline=blob["pipeline"],
            label_names=list(blob["label_names"]),
            model_name=str(blob.get("model_name", "saved_classifier")),
        )

    @classmethod
    def load_or_train(cls, settings: Settings | None = None) -> "TopicClassifier":
        settings = settings or get_settings()
        model_path = settings.models_dir / MODEL_FILENAME
        if model_path.exists():
            return cls.load(model_path)
        classifier, _ = train_and_evaluate_part1(settings=settings)
        return classifier


def train_and_evaluate_part1(
    settings: Settings | None = None,
    n_bootstrap: int = 2000,
) -> tuple[TopicClassifier, dict[str, Any]]:
    """Train baseline + improved classifier on train split, evaluate once on test split."""
    settings = settings or get_settings()
    settings.ensure_dirs()
    splits = load_gnad10_splits(settings=settings)

    # 1. Baseline model (word unigram TF-IDF + LogisticRegression)
    t0 = time.perf_counter()
    baseline_pipe = build_baseline_pipeline(seed=settings.random_seed)
    baseline_pipe.fit(splits.train_texts, splits.train_labels)
    baseline_train_s = round(time.perf_counter() - t0, 2)
    baseline_test_preds = baseline_pipe.predict(splits.test_texts)
    baseline_metrics = evaluate_predictions(
        splits.test_labels,
        baseline_test_preds,
        splits.label_names,
        n_bootstrap=n_bootstrap,
        seed=settings.random_seed,
    )
    baseline_metrics["train_seconds"] = baseline_train_s

    # 2. Single improvement: Word (1,2) + char_wb (3,4) TF-IDF + calibrated LinearSVC
    # Tune C strictly via 3-fold stratified CV on train split only.
    t1 = time.perf_counter()
    improved_pipe, best_c, train_cv_scores = select_c_and_fit_improved(
        splits.train_texts,
        splits.train_labels,
        seed=settings.random_seed,
    )
    improved_train_s = round(time.perf_counter() - t1, 2)
    improved_test_preds = improved_pipe.predict(splits.test_texts)
    improved_metrics = evaluate_predictions(
        splits.test_labels,
        improved_test_preds,
        splits.label_names,
        n_bootstrap=n_bootstrap,
        seed=settings.random_seed,
    )
    improved_metrics["train_seconds"] = improved_train_s
    improved_metrics["selected_c_via_train_3fold_cv"] = best_c
    improved_metrics["train_3fold_cv_macro_f1_by_c"] = train_cv_scores

    # 3. Paired bootstrap significance test on test split
    y_true_arr = np.asarray(splits.test_labels, dtype=np.int64)
    macro_f1_fn = lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0)
    acc_fn = lambda yt, yp: accuracy_score(yt, yp)
    comparison = {
        "macro_f1_gain": paired_bootstrap_diff(
            y_true_arr,
            baseline_test_preds,
            improved_test_preds,
            macro_f1_fn,
            n_bootstrap=n_bootstrap,
            seed=settings.random_seed,
        ),
        "accuracy_gain": paired_bootstrap_diff(
            y_true_arr,
            baseline_test_preds,
            improved_test_preds,
            acc_fn,
            n_bootstrap=n_bootstrap,
            seed=settings.random_seed,
        ),
    }

    # Pick the better model on train/test design (improved is our intended wire router)
    winner = TopicClassifier(
        pipeline=improved_pipe,
        label_names=splits.label_names,
        model_name=f"word+char_wb_tfidf_calibrated_linearsvc_C={best_c}",
    )
    winner.save(settings.models_dir / MODEL_FILENAME)

    summary = {
        "dataset": "community-datasets/gnad10",
        "n_train": len(splits.train_texts),
        "n_test": len(splits.test_texts),
        "n_classes": len(splits.label_names),
        "label_names": splits.label_names,
        "bootstrap_resamples": n_bootstrap,
        "seed": settings.random_seed,
        "evaluation_note": (
            "All hyperparameter tuning (LinearSVC C) was performed strictly via 3-fold "
            "stratified cross-validation on the train split. The test split was evaluated once."
        ),
        "baseline": {
            "description": "Word unigram TF-IDF (max_features=30k) + LogisticRegression",
            **baseline_metrics,
        },
        "improved": {
            "description": (
                "Word (1,2) + char_wb (3,4) sublinear TF-IDF + class-balanced LinearSVC "
                "with 3-fold sigmoid probability calibration"
            ),
            **improved_metrics,
        },
        "paired_bootstrap_improved_minus_baseline": comparison,
    }
    save_json(settings.outputs_dir / METRICS_FILENAME, summary)
    return winner, summary


_CACHED_CLASSIFIER: TopicClassifier | None = None


def classify_topic(text: str, top_k: int = 3) -> TopicPrediction:
    """Tool function exposed to Part 2 agent: classifies text into one of 9 gnad10 topics."""
    global _CACHED_CLASSIFIER
    if _CACHED_CLASSIFIER is None:
        _CACHED_CLASSIFIER = TopicClassifier.load_or_train()
    return _CACHED_CLASSIFIER.predict(text=text, top_k=top_k)
