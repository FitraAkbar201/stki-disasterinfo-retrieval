"""Tes Tahap 4-5 versi dense/hybrid.

Memakai encoder tiruan (bag-of-words + sinonim) agar tes cepat, deterministik,
dan tidak perlu mengunduh model Sentence-BERT. Tes dengan model asli ada di
bagian bawah dan hanya jalan bila STKI_TEST_SBERT=1.
"""
import os
import re
import zlib

import numpy as np
import pytest

from src import dense, similarity
from src.build_index import (build_dense_index, load_dense_index,
                             save_dense_index)
from src.search_engine import SearchEngine

DIM = 4096
# "makna" tiruan: kata-kata ini dianggap satu konsep oleh encoder tiruan
SYNONYMS = {"quake": "earthquake", "tremor": "earthquake", "inundation": "flood",
            "deluge": "flood", "blaze": "fire", "typhoon": "hurricane"}


class FakeModel:
    """Meniru SentenceTransformer.encode(): kata -> bucket hash, sinonim sebucket."""

    def encode(self, texts, **kwargs):
        out = np.zeros((len(texts), DIM), dtype="float32")
        for i, text in enumerate(texts):
            for w in re.findall(r"[a-z]+", text.lower()):
                w = SYNONYMS.get(w, w)
                out[i, zlib.crc32(w.encode()) % DIM] += 1.0
        return out


@pytest.fixture(scope="module")
def engine():
    return SearchEngine.build().build_dense(model=FakeModel())


# ---------- dense.py ----------
def test_encode_is_unit_length():
    emb = dense.encode(FakeModel(), ["flood in city", "earthquake nepal"])
    assert emb.shape == (2, DIM) and emb.dtype == np.float32
    assert np.linalg.norm(emb, axis=1) == pytest.approx([1.0, 1.0])


def test_faiss_self_match_is_one():
    emb = dense.encode(FakeModel(), ["flood city", "quake nepal", "fire forest"])
    index = dense.DenseIndex(dense.build_faiss_index(emb), model=FakeModel())
    scores = index.scores("quake nepal")
    assert max(scores, key=scores.get) == 1
    assert scores[1] == pytest.approx(1.0, abs=1e-5)


def test_empty_query_gives_no_scores():
    emb = dense.encode(FakeModel(), ["flood city"])
    index = dense.DenseIndex(dense.build_faiss_index(emb), model=FakeModel())
    assert index.scores("   ") == {}


# ---------- build_index: simpan & muat ----------
def test_dense_index_save_load_roundtrip(tmp_path):
    data = build_dense_index(model=FakeModel())
    assert data["faiss"].ntotal == data["n_docs"] == len(data["doc_ids"])
    f, m = str(tmp_path / "d.faiss"), str(tmp_path / "d.json")
    save_dense_index(data, f, m)
    loaded = load_dense_index(f, m)
    assert loaded["doc_ids"] == data["doc_ids"]
    assert loaded["faiss"].ntotal == data["n_docs"]


def test_load_dense_rejects_out_of_sync_index(tmp_path):
    data = build_dense_index(model=FakeModel())
    data["doc_ids"] = data["doc_ids"][::-1]          # urutan tidak sama dengan CSV
    f, m = str(tmp_path / "d.faiss"), str(tmp_path / "d.json")
    save_dense_index(data, f, m)
    with pytest.raises(ValueError, match="tidak sinkron"):
        SearchEngine.build().load_dense(f, m, model=FakeModel())


# ---------- skor gabungan ----------
def test_normalize_scores_treats_missing_docs_as_zero():
    # 3 dari 5 dokumen punya skor; yang terendah (0.2) tidak boleh jadi 0
    norm = similarity.normalize_scores({0: 0.8, 1: 0.4, 2: 0.2}, n_docs=5)
    assert norm[0] == pytest.approx(1.0)
    assert norm[2] == pytest.approx(0.25)
    assert similarity.normalize_scores({}, 5) == {}
    assert similarity.normalize_scores({0: 0.5, 1: 0.5}, 2) == {0: 0.0, 1: 0.0}


def test_hybrid_alpha_extremes_match_single_methods():
    t, d = {0: 1.0, 1: 0.5}, {1: 0.9, 2: 0.3}
    only_t = similarity.hybrid_scores(t, d, 3, alpha=1.0)
    only_d = similarity.hybrid_scores(t, d, 3, alpha=0.0)
    assert only_t[0] > only_t[1] > only_t[2]
    assert only_d[1] > only_d[2] > only_d[0]


# ---------- SearchEngine 3 mode ----------
@pytest.mark.parametrize("mode", ["tfidf", "semantic", "hybrid"])
def test_all_modes_sorted_bounded_and_ranked(engine, mode):
    res = engine.search("earthquake nepal", top_k=10, mode=mode)
    scores = [r["score"] for r in res]
    assert res and scores == sorted(scores, reverse=True)
    assert [r["rank"] for r in res] == list(range(1, len(res) + 1))
    assert all(r["mode"] == mode for r in res)


def test_default_mode_is_classic_tfidf(engine):
    assert engine.search("flood colorado") == engine.search("flood colorado", mode="tfidf")


def test_semantic_finds_synonym_that_tfidf_misses(engine):
    # "inundation" tidak muncul di korpus, tetapi bagi encoder tiruan sama
    # dengan "flood". TF-IDF buta terhadap kata ini; semantic tidak.
    assert engine.search("inundation", mode="tfidf") == []
    sem = engine.search("inundation", top_k=5, mode="semantic")
    assert sem and all("flood" in r["text"].lower() for r in sem)


def test_hybrid_exposes_component_scores(engine):
    top = engine.search("nepal earthquake", mode="hybrid")[0]
    assert {"score_tfidf", "score_semantic"} <= set(top)
    assert "score_tfidf" not in engine.search("nepal earthquake", mode="tfidf")[0]


def test_hybrid_falls_back_to_semantic_when_query_is_oov(engine):
    # query di luar vocabulary TF-IDF -> kontribusi TF-IDF nol, hybrid tetap
    # memberi hasil dari sisi semantic
    hyb = engine.search("inundation", mode="hybrid")
    assert hyb and all(r["score_tfidf"] == 0 for r in hyb)
    assert hyb[0]["score_semantic"] > 0


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_filters_apply_in_every_mode(engine, mode):
    res = engine.search("people killed", top_k=20, disaster_type="flood", mode=mode)
    assert res and all(r["disaster_type"] == "flood" for r in res)
    res = engine.search("earthquake", top_k=20, year=2015, mode=mode)
    assert res and all(r["year"] == 2015 for r in res)


def test_empty_query_returns_empty_in_all_modes(engine):
    for mode in ("tfidf", "semantic", "hybrid"):
        assert engine.search("   ", mode=mode) == []


def test_invalid_mode_raises(engine):
    with pytest.raises(ValueError, match="mode"):
        engine.search("flood", mode="bm25")


def test_semantic_without_dense_index_gives_clear_error():
    plain = SearchEngine.build()           # tanpa indeks dense
    assert plain.search("flood")           # tfidf tetap jalan
    with pytest.raises(ValueError, match="build_index"):
        plain.search("flood", mode="semantic")
    with pytest.raises(ValueError, match="build_index"):
        plain.search("flood", mode="hybrid")


# ---------- model Sentence-BERT asli (opsional) ----------
@pytest.mark.skipif(os.environ.get("STKI_TEST_SBERT") != "1",
                    reason="set STKI_TEST_SBERT=1 untuk menguji model asli")
def test_real_sbert_semantic_beats_keywords():
    eng = SearchEngine.build().build_dense()
    res = eng.search("ground shaking in nepal", top_k=5, mode="semantic")
    assert any("nepal" in r["text"].lower() for r in res)
