"""Uji Tahap 4: TF-IDF manual, inverted index, dan pembangunan indeks."""
import math

import pytest

from src import tfidf
from src.build_index import build_index, load_index, save_index, summarize


# ---------- rumus (dihitung tangan) ----------
def test_tf_log_weight():
    tf = tfidf.term_frequency(["flood", "flood", "flood", "city"])
    assert tf["flood"] == pytest.approx(1 + math.log10(3))
    assert tf["city"] == pytest.approx(1.0)


def test_document_frequency_counts_documents_not_occurrences():
    docs = [["flood", "flood", "city"], ["flood"], ["quake"]]
    df = tfidf.document_frequency(docs)
    assert df["flood"] == 2          # muncul di 2 dokumen, bukan 3 kali
    assert df["city"] == 1 and df["quake"] == 1


def test_idf_formula():
    docs = [["flood", "city"], ["flood"], ["quake"], ["quake", "city"]]
    df = tfidf.document_frequency(docs)
    idf = tfidf.inverse_document_frequency(df, len(docs))
    assert df["flood"] == 2
    assert idf["flood"] == pytest.approx(math.log10(4 / 2) + 1)


def test_rarer_term_has_higher_idf():
    docs = [["flood", "city"], ["flood", "nepal"], ["flood", "quake"]]
    idf = tfidf.inverse_document_frequency(tfidf.document_frequency(docs), 3)
    assert idf["nepal"] > idf["flood"]
    assert idf["flood"] == pytest.approx(1.0)    # ada di semua dokumen -> log10(1) + 1


def test_vectors_are_unit_length():
    docs = [["flood", "city", "city"], ["quake", "nepal"]]
    idf = tfidf.inverse_document_frequency(tfidf.document_frequency(docs), 2)
    for vec in tfidf.build_vectors(docs, idf):
        assert math.sqrt(sum(w * w for w in vec.values())) == pytest.approx(1.0)


def test_l2_normalize_empty_vector():
    assert tfidf.l2_normalize({}) == {}


# ---------- inverted index ----------
@pytest.fixture
def small_index():
    docs = [["flood", "city", "flood"], ["quake", "nepal"], ["flood", "nepal", "kill"]]
    idf = tfidf.inverse_document_frequency(tfidf.document_frequency(docs), len(docs))
    vectors = tfidf.build_vectors(docs, idf)
    return vectors, tfidf.build_inverted_index(vectors)


def test_inverted_index_lists_only_documents_containing_term(small_index):
    _, index = small_index
    assert sorted(d for d, _ in index["flood"]) == [0, 2]
    assert sorted(d for d, _ in index["nepal"]) == [1, 2]
    assert [d for d, _ in index["quake"]] == [1]


def test_inverted_index_weights_match_vectors(small_index):
    vectors, index = small_index
    for term, postings in index.items():
        for doc_idx, weight in postings:
            assert weight == pytest.approx(vectors[doc_idx][term])


def test_inverted_index_covers_every_term_of_every_vector(small_index):
    vectors, index = small_index
    assert set(index) == {t for v in vectors for t in v}


# ---------- membangun indeks dari data nyata ----------
@pytest.fixture(scope="module")
def data():
    return build_index()


def test_build_index_shape(data):
    assert data["n_docs"] == 500
    assert set(data["idf"]) == set(data["index"])
    assert all(v >= 1.0 for v in data["idf"].values())
    # IDF tertinggi = term yang hanya ada di 1 dokumen
    assert max(data["idf"].values()) == pytest.approx(math.log10(500 / 1) + 1)


def test_build_index_every_document_vector_is_unit_length(data):
    sq = {}
    for postings in data["index"].values():
        for doc_idx, w in postings:
            assert 0 < w <= 1.0
            sq[doc_idx] = sq.get(doc_idx, 0.0) + w * w
    assert len(sq) == 500
    assert all(v == pytest.approx(1.0) for v in sq.values())


def test_save_and_load_roundtrip(data, tmp_path):
    path = tmp_path / "index.json"
    save_index(data, str(path))
    loaded = load_index(str(path))
    assert loaded["idf"] == pytest.approx(data["idf"])
    assert len(loaded["index"]) == len(data["index"])
    term = next(iter(data["index"]))
    assert [d for d, _ in loaded["index"][term]] == [d for d, _ in data["index"][term]]


def test_summarize_mentions_key_figures(data):
    text = summarize(data)
    assert "Dokumen" in text and "500" in text and "Term unik" in text
