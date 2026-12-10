"""Tahap 5 - Mesin pencari: build/load indeks, ranking, snippet.

Tiga mode pencarian (parameter `mode` pada `search`):
    tfidf     TF-IDF + inverted index + cosine (baseline klasik, default)
    semantic  Sentence-BERT + FAISS (mencocokkan makna, bukan kata)
    hybrid    gabungan skor keduanya: alpha * tfidf + (1 - alpha) * semantic
"""
import json
import os
import re

import pandas as pd

from src.config import (DATA_CSV, DEFAULT_MODE, DENSE_INDEX_FILE,
                        DENSE_META_FILE, DENSE_MIN_SCORE, HYBRID_ALPHA,
                        SEARCH_MODES, TEXT_COLUMN, TOP_K)
from src.preprocessing import preprocess
from src import similarity, tfidf
from src.build_index import INDEX_FILE, build_dense_index, load_dense_index, save_dense_index
from src.dense import DenseIndex


class SearchEngine:
    def __init__(self, df, idf, inverted_index, dense_index=None):
        self.df = df.reset_index(drop=True)
        self.idf = idf
        self.inverted_index = inverted_index
        self.dense = dense_index          # DenseIndex atau None (mode tfidf saja)

    # ---------- membangun & menyimpan indeks ----------
    @classmethod
    def build(cls, csv_path=DATA_CSV):
        df = pd.read_csv(csv_path)
        docs_tokens = [preprocess(t) for t in df[TEXT_COLUMN]]
        idf = tfidf.inverse_document_frequency(
            tfidf.document_frequency(docs_tokens), len(df))
        vectors = tfidf.build_vectors(docs_tokens, idf)
        return cls(df, idf, tfidf.build_inverted_index(vectors))

    def save(self, path=INDEX_FILE):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"idf": self.idf, "index": self.inverted_index}, f)

    @classmethod
    def load(cls, path=INDEX_FILE, csv_path=DATA_CSV, dense_path=DENSE_INDEX_FILE,
             dense_meta_path=DENSE_META_FILE):
        """Muat indeks TF-IDF; indeks dense ikut dimuat bila filenya ada."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        engine = cls(pd.read_csv(csv_path), data["idf"], data["index"])
        if os.path.exists(dense_path) and os.path.exists(dense_meta_path):
            engine.load_dense(dense_path, dense_meta_path)
        return engine

    @classmethod
    def load_or_build(cls):
        if os.path.exists(INDEX_FILE):
            return cls.load()
        engine = cls.build()
        engine.save()
        return engine

    # ---------- indeks dense (opsional) ----------
    def build_dense(self, model=None, save=False):
        """Bangun indeks dense dari dokumen yang sedang dimuat."""
        data = build_dense_index(df=self.df, model=model)
        self.dense = DenseIndex(data["faiss"], data["model_name"], model=model)
        if save:
            save_dense_index(data)
        return self

    def load_dense(self, path=DENSE_INDEX_FILE, meta_path=DENSE_META_FILE, model=None):
        data = load_dense_index(path, meta_path)
        if data["doc_ids"] != [int(d) for d in self.df["doc_id"]]:
            raise ValueError("Indeks dense tidak sinkron dengan CSV; "
                             "jalankan: python -m src.build_index --mode dense")
        self.dense = DenseIndex(data["faiss"], data["model_name"], model=model)
        return self

    # ---------- pencarian ----------
    def _tfidf_scores(self, query):
        q_vec = similarity.query_vector(preprocess(query), self.idf)
        return similarity.cosine_scores(q_vec, self.inverted_index)

    def _dense_scores(self, query):
        if self.dense is None:
            raise ValueError("Indeks dense belum tersedia; jalankan: "
                             "python -m src.build_index --mode dense")
        scores = self.dense.scores(query, k=len(self.df))
        return {d: s for d, s in scores.items() if s > DENSE_MIN_SCORE}

    def _rank(self, query, mode, alpha):
        """Daftar (doc_idx, skor, rincian) urut dari skor tertinggi."""
        if mode == "tfidf":
            scores = self._tfidf_scores(query)
            parts = {}
        elif mode == "semantic":
            scores = self._dense_scores(query)
            parts = {}
        else:  # hybrid
            tf_scores = self._tfidf_scores(query)
            dn_scores = self._dense_scores(query)
            scores = similarity.hybrid_scores(tf_scores, dn_scores, len(self.df), alpha)
            scores = {d: s for d, s in scores.items() if s > 0}
            parts = {d: {"score_tfidf": round(tf_scores.get(d, 0.0), 4),
                         "score_semantic": round(dn_scores.get(d, 0.0), 4)}
                     for d in scores}
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return [(d, s, parts.get(d, {})) for d, s in ranked]

    def search(self, query, top_k=TOP_K, disaster_type=None, year=None,
               mode=DEFAULT_MODE, alpha=HYBRID_ALPHA):
        """Kembalikan list dict hasil, diurutkan dari skor tertinggi.

        mode : "tfidf" | "semantic" | "hybrid"
        alpha: bobot TF-IDF pada mode hybrid (0 = semantic saja, 1 = TF-IDF saja)
        """
        if mode not in SEARCH_MODES:
            raise ValueError(f"mode harus salah satu dari {SEARCH_MODES}, bukan {mode!r}")
        if not query.strip():
            return []

        results = []
        for doc_idx, score, parts in self._rank(query, mode, alpha):
            row = self.df.iloc[int(doc_idx)]
            if disaster_type and row["disaster_type"] != disaster_type:
                continue
            if year and int(row["year"]) != int(year):
                continue
            results.append({
                "rank": len(results) + 1,
                "doc_id": int(row["doc_id"]),
                "score": round(score, 4),
                "text": row[TEXT_COLUMN],
                "snippet": make_snippet(row[TEXT_COLUMN], query),
                "event": row["event"],
                "disaster_type": row["disaster_type"],
                "year": int(row["year"]),
                "mode": mode,
                **parts,
            })
            if len(results) == top_k:
                break
        return results

    def get_document(self, doc_id):
        rows = self.df[self.df["doc_id"] == doc_id]
        return None if rows.empty else rows.iloc[0].to_dict()


def make_snippet(text, query, width=140):
    """Potong teks di sekitar kemunculan pertama kata query."""
    if len(text) <= width:
        return text
    words = [w for w in re.findall(r"[a-zA-Z]+", query.lower()) if len(w) > 2]
    pos = min((text.lower().find(w) for w in words if w in text.lower()),
              default=0)
    start = max(0, pos - width // 4)
    snippet = text[start:start + width].strip()
    return ("..." if start else "") + snippet + ("..." if start + width < len(text) else "")
