"""Tests for Part 2 hybrid NewsArchive retriever and German compound matching."""

from __future__ import annotations

from sourcera_briefing.archive import NewsArchive, tokenize_bm25
from sourcera_briefing.schemas import Article


def _make_sample_archive() -> NewsArchive:
    articles = [
        Article(
            article_id="gnad-00001",
            split="train",
            text=(
                "Der VW-Abgasskandal erschüttert die Autobranche. In Österreich sind "
                "hunderttausende Dieselfahrzeuge von Volkswagen von der manipulierten "
                "Software betroffen."
            ),
            true_label="Wirtschaft",
            predicted_topic="Wirtschaft",
            topic_confidence=0.92,
        ),
        Article(
            article_id="gnad-00002",
            split="test",
            text=(
                "Die Abwicklung der Hypo Alpe Adria und der Bad Bank Heta sorgt in "
                "Kärnten für Milliardenrisiken bei Gläubigern und dem Land."
            ),
            true_label="Wirtschaft",
            predicted_topic="Wirtschaft",
            topic_confidence=0.88,
        ),
        Article(
            article_id="gnad-00003",
            split="train",
            text=(
                "Bei der Bundespräsidentenwahl treten Alexander Van der Bellen und "
                "Norbert Hofer in der Stichwahl gegeneinander an."
            ),
            true_label="Inland",
            predicted_topic="Inland",
            topic_confidence=0.95,
        ),
        Article(
            article_id="gnad-00004",
            split="train",
            text=(
                "Das österreichische Fußball-Nationalteam bereitet sich auf die "
                "Europameisterschaft in Frankreich vor."
            ),
            true_label="Sport",
            predicted_topic="Sport",
            topic_confidence=0.97,
        ),
    ]
    return NewsArchive.build(articles=articles, classifier=None)


def test_tokenize_bm25_splits_german_hyphens_and_drops_stopwords() -> None:
    toks = tokenize_bm25("VW-Abgasskandal: Was ist passiert in Österreich?")
    assert "vw" in toks
    assert "abgasskandal" in toks
    assert "österreich" in toks
    assert "was" not in toks
    assert "ist" not in toks


def test_archive_hybrid_search_and_get_article() -> None:
    archive = _make_sample_archive()

    hits = archive.search("VW Abgasskandal Österreich Diesel", top_k=3)
    assert len(hits) >= 1
    assert hits[0].article_id == "gnad-00001"

    hits_hypo = archive.search("Hypo Alpe Adria Heta Abwicklung", top_k=3)
    assert hits_hypo[0].article_id == "gnad-00002"

    # Topic filter routes cleanly to Inland
    hits_inland = archive.search("Wahl Kandidaten", top_k=3, topic="Inland")
    assert hits_inland[0].article_id == "gnad-00003"

    # Exact lookup works and unknown ID returns None
    art = archive.get_article("gnad-00002")
    assert art is not None and "Heta" in art.text
    assert archive.get_article("gnad-99999") is None

    # Out-of-coverage query returns zero or very weak lexical hits
    hits_ooc = archive.search("ChatGPT Large Language Model OpenAI", top_k=3)
    assert all(h.bm25_score == 0.0 for h in hits_ooc)
