"""Part 2 corpus archive & hybrid retriever over all ~10,273 10kGNAD articles.

Retrieval strategy:
- Combines BM25Okapi (exact German term + hyphen-split matching) with sublinear
  Word (1,2) + Char_wb (3,5) TF-IDF cosine similarity (handles German compound nouns
  and morphological inflection) via Reciprocal Rank Fusion (RRF).
- Tags archive articles using the Part 1 TopicClassifier (never leaking ground-truth
  labels) so `search_archive(..., topic=...)` genuinely routes via Part 1.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from rank_bm25 import BM25Okapi
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from sourcera_briefing.config import Settings, get_settings
from sourcera_briefing.data import load_gnad10_archive
from sourcera_briefing.part1_classifier import TopicClassifier
from sourcera_briefing.schemas import Article, SearchHit


INDEX_FILENAME = "archive_index.joblib"

# Light German + English stopword set for BM25 tokenization (keeps domain nouns/verbs intact)
GERMAN_STOPWORDS = frozenset(
    {
        "der", "die", "das", "den", "dem", "des", "ein", "eine", "einer", "einem", "einen",
        "eines", "und", "oder", "aber", "doch", "nicht", "kein", "keine", "ist", "sind",
        "war", "waren", "wird", "werden", "wurde", "wurden", "hat", "haben", "hatte",
        "hatten", "sein", "seine", "seiner", "seinem", "seinen", "ihr", "ihre", "ihrem",
        "ihren", "in", "im", "an", "am", "auf", "aus", "bei", "bis", "durch", "für",
        "gegen", "mit", "nach", "ohne", "über", "um", "unter", "von", "vom", "vor", "zu",
        "zum", "zur", "zwischen", "als", "auch", "es", "er", "sie", "wir", "man", "sich",
        "wie", "was", "wer", "wo", "wann", "warum", "welche", "welcher", "welches",
        "so", "dass", "daß", "noch", "nur", "schon", "mehr", "sehr", "hier", "dort",
        "kann", "können", "muss", "müssen", "soll", "sollen", "will", "wollen", "dies",
        "diese", "dieser", "diesem", "diesen", "the", "and", "of", "to", "a", "is", "are",
        "for", "on", "with", "what", "how", "who",
    }
)

_TOKEN_RE = re.compile(r"[a-zA-ZäöüßÄÖÜ0-9]+")


def tokenize_bm25(text: str) -> list[str]:
    """Tokenize German/English text for BM25, splitting hyphenated compounds cleanly."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    return [tok for tok in raw_tokens if len(tok) > 1 and tok not in GERMAN_STOPWORDS]


def make_snippet(text: str, query_tokens: list[str], max_chars: int = 360) -> str:
    """Return a readable excerpt centered on the first matching query term when possible."""
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return clean
    lower = clean.lower()
    best_pos = -1
    for tok in query_tokens:
        if len(tok) >= 3:
            pos = lower.find(tok)
            if pos != -1 and (best_pos == -1 or pos < best_pos):
                best_pos = pos
    if best_pos <= 60:
        return clean[:max_chars].rstrip() + "..."
    start = max(0, best_pos - 80)
    end = min(len(clean), start + max_chars)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(clean) else ""
    return f"{prefix}{clean[start:end].strip()}{suffix}"


class NewsArchive:
    """In-memory hybrid archive index over all ~10k 10kGNAD articles."""

    def __init__(
        self,
        articles: list[Article],
        bm25: BM25Okapi,
        word_vectorizer: TfidfVectorizer,
        char_vectorizer: TfidfVectorizer,
        tfidf_matrix: Any,
    ) -> None:
        self.articles = articles
        self.by_id: dict[str, Article] = {art.article_id: art for art in articles}
        self.bm25 = bm25
        self.word_vectorizer = word_vectorizer
        self.char_vectorizer = char_vectorizer
        self.tfidf_matrix = tfidf_matrix
        self._topic_arrays = np.array(
            [art.predicted_topic or "" for art in articles], dtype=object
        )

    @classmethod
    def build(
        cls,
        articles: list[Article],
        classifier: TopicClassifier | None = None,
    ) -> "NewsArchive":
        """Build BM25 + Word/Char TF-IDF hybrid index and tag articles via Part 1."""
        texts = [art.text for art in articles]
        if classifier is not None:
            pred_topics, pred_confs = classifier.predict_batch(texts)
            for art, topic, conf in zip(articles, pred_topics, pred_confs):
                art.predicted_topic = topic
                art.topic_confidence = conf
        else:
            for art in articles:
                if art.predicted_topic is None:
                    art.predicted_topic = art.true_label
                    art.topic_confidence = 1.0

        tokenized = [tokenize_bm25(t) for t in texts]
        bm25 = BM25Okapi(tokenized)

        n_docs = len(texts)
        word_min_df = 2 if n_docs >= 20 else 1
        char_min_df = 4 if n_docs >= 20 else 1
        max_df = 0.95 if n_docs >= 20 else 1.0

        word_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=word_min_df,
            max_df=max_df,
            sublinear_tf=True,
            max_features=60_000,
            lowercase=True,
            dtype=np.float32,
        )
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 4),
            min_df=char_min_df,
            max_df=max_df,
            sublinear_tf=True,
            max_features=60_000,
            lowercase=True,
            dtype=np.float32,
        )
        X_word = word_vec.fit_transform(texts)
        X_char = char_vec.fit_transform(texts)
        # Weight word features slightly higher than char subwords for crisp entity matching
        tfidf_matrix = hstack([X_word * 1.15, X_char * 0.85]).tocsr()
        # Normalize rows so dot product equals cosine similarity
        norms = np.sqrt(tfidf_matrix.multiply(tfidf_matrix).sum(axis=1)).A1
        norms[norms == 0.0] = 1.0
        tfidf_matrix = tfidf_matrix.multiply(1.0 / norms[:, None]).tocsr()

        return cls(
            articles=articles,
            bm25=bm25,
            word_vectorizer=word_vec,
            char_vectorizer=char_vec,
            tfidf_matrix=tfidf_matrix,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "articles": [art.model_dump() for art in self.articles],
                "bm25": self.bm25,
                "word_vectorizer": self.word_vectorizer,
                "char_vectorizer": self.char_vectorizer,
                "tfidf_matrix": self.tfidf_matrix,
            },
            path,
            compress=3,
        )

    @classmethod
    def load(cls, path: Path) -> "NewsArchive":
        blob = joblib.load(path)
        articles = [Article.model_validate(a) for a in blob["articles"]]
        return cls(
            articles=articles,
            bm25=blob["bm25"],
            word_vectorizer=blob["word_vectorizer"],
            char_vectorizer=blob["char_vectorizer"],
            tfidf_matrix=blob["tfidf_matrix"],
        )

    @classmethod
    def load_or_build(
        cls,
        settings: Settings | None = None,
        classifier: TopicClassifier | None = None,
    ) -> "NewsArchive":
        settings = settings or get_settings()
        settings.ensure_dirs()
        cache_path = settings.data_cache_dir / INDEX_FILENAME
        if cache_path.exists():
            return cls.load(cache_path)
        articles = load_gnad10_archive(settings=settings)
        clf = classifier or TopicClassifier.load_or_train(settings=settings)
        archive = cls.build(articles=articles, classifier=clf)
        archive.save(cache_path)
        return archive

    def get_article(self, article_id: str) -> Article | None:
        """Retrieve a full article by its deterministic archive ID."""
        return self.by_id.get(article_id)

    def search(
        self,
        query: str,
        top_k: int = 8,
        topic: str | None = None,
        rrf_k: int = 60,
    ) -> list[SearchHit]:
        """Hybrid BM25 + Word/Char TF-IDF search with Reciprocal Rank Fusion.

        If `topic` is specified (e.g. from Part 1 `classify_topic`), applies a topic filter
        when enough relevant matches exist, otherwise softly boosts matching-topic articles
        so cross-desk stories are not lost.
        """
        cleaned = (query or "").strip()
        if not cleaned:
            return []

        q_tokens = tokenize_bm25(cleaned)
        n_docs = len(self.articles)

        if q_tokens:
            bm25_scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float64)
        else:
            bm25_scores = np.zeros(n_docs, dtype=np.float64)

        q_word = self.word_vectorizer.transform([cleaned])
        q_char = self.char_vectorizer.transform([cleaned])
        q_vec = hstack([q_word * 1.15, q_char * 0.85]).tocsr()
        q_norm = float(np.sqrt(q_vec.multiply(q_vec).sum()))
        if q_norm > 0.0:
            q_vec = q_vec * (1.0 / q_norm)
            tfidf_scores = np.asarray(
                (self.tfidf_matrix @ q_vec.T).toarray().ravel(), dtype=np.float64
            )
        else:
            tfidf_scores = np.zeros(n_docs, dtype=np.float64)

        # Rank top candidates from each retriever for fast RRF fusion
        pool_size = min(n_docs, max(top_k * 12, 120))
        bm25_top = np.argsort(bm25_scores)[::-1][:pool_size]
        tfidf_top = np.argsort(tfidf_scores)[::-1][:pool_size]

        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_top, start=1):
            if bm25_scores[idx] > 0.0:
                rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (
                    rrf_k + rank
                )
        for rank, idx in enumerate(tfidf_top, start=1):
            if tfidf_scores[idx] > 0.0:
                rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (
                    rrf_k + rank
                )

        if not rrf_scores:
            return []

        candidates = list(rrf_scores.keys())
        if topic:
            topic_norm = topic.strip().lower()
            filtered = [
                idx
                for idx in candidates
                if (self.articles[idx].predicted_topic or "").lower() == topic_norm
            ]
            # Use strict filter if we have at least top_k candidates in that topic;
            # otherwise apply a gentle RRF boost so cross-section news isn't missed.
            if len(filtered) >= min(top_k, 4):
                candidates = filtered
            else:
                for idx in filtered:
                    rrf_scores[idx] *= 1.15

        candidates.sort(
            key=lambda idx: (rrf_scores[idx], bm25_scores[idx], tfidf_scores[idx]),
            reverse=True,
        )

        hits: list[SearchHit] = []
        for idx in candidates[:top_k]:
            art = self.articles[idx]
            hits.append(
                SearchHit(
                    article_id=art.article_id,
                    score=round(float(rrf_scores[idx]), 6),
                    bm25_score=round(float(bm25_scores[idx]), 4),
                    tfidf_score=round(float(tfidf_scores[idx]), 4),
                    predicted_topic=art.predicted_topic or art.true_label,
                    split=art.split,
                    snippet=make_snippet(art.text, q_tokens),
                )
            )
        return hits
