import math
import pytest

from src import similarity, tfidf
from src.build_index import build_index
from src.search_engine import SearchEngine, make_snippet


# ---------- cosine similarity (dihitung tangan) ----------
def test_cosine_identical_doc_is_one():
    docs = [["flood", "city"], ["quake", "nepal"], ["fire", "forest"]]
    idf = tfidf.inverse_document_frequency(tfidf.document_frequency(docs), 3)
    vectors = tfidf.build_vectors(docs, idf)
    index = tfidf.build_inverted_index(vectors)
    scores = similarity.cosine_scores(similarity.query_vector(["flood", "city"], idf), index)
    assert scores[0] == pytest.approx(1.0)
    assert 1 not in scores and 2 not in scores   # dokumen tanpa term query tidak dihitung


def test_query_oov_terms_ignored():
    idf = {"flood": 1.5}
    assert similarity.query_vector(["zzz"], idf) == {}


# ---------- mesin pencari end-to-end ----------
@pytest.fixture(scope="module")
def engine():
    return SearchEngine.build()


def test_results_sorted_and_bounded(engine):
    res = engine.search("earthquake nepal", top_k=10)
    scores = [r["score"] for r in res]
    assert scores == sorted(scores, reverse=True)
    assert all(0 < s <= 1.0001 for s in scores)
    assert [r["rank"] for r in res] == list(range(1, len(res) + 1))


def test_relevant_top_result(engine):
    top = engine.search("nepal earthquake")[0]
    assert "nepal" in top["text"].lower()


def test_unknown_query_returns_empty(engine):
    assert engine.search("xyzzyqwerty") == []
    assert engine.search("") == []


def test_filter_by_type_and_year(engine):
    res = engine.search("people killed", top_k=20, disaster_type="flood")
    assert res and all(r["disaster_type"] == "flood" for r in res)
    res = engine.search("earthquake", top_k=20, year=2015)
    assert res and all(r["year"] == 2015 for r in res)


def test_save_and_load_roundtrip(engine, tmp_path):
    path = tmp_path / "index.json"
    engine.save(str(path))
    loaded = SearchEngine.load(str(path))
    a = engine.search("flood colorado")
    b = loaded.search("flood colorado")
    assert [r["doc_id"] for r in a] == [r["doc_id"] for r in b]


def test_snippet_short_text_unchanged():
    assert make_snippet("short text", "short") == "short text"


def test_build_index_matches_search_engine_index(engine):
    data = build_index()
    assert data["idf"] == pytest.approx(engine.idf)
    assert {t: [d for d, _ in p] for t, p in data["index"].items()} == \
           {t: [d for d, _ in p] for t, p in engine.inverted_index.items()}
