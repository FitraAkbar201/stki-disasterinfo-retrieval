"""Tahap 5 - Vektor query dan cosine similarity.

Memakai bobot TF-IDF dan inverted index dari tfidf.py (Tahap 4).
    cosine(q, d) = sum_t w'(t,q) * w'(t,d)
karena kedua vektor sudah dinormalisasi L2, cosine sama dengan dot product.

Di bagian bawah ada penggabungan skor TF-IDF dan semantic untuk mode hybrid.
"""
from collections import defaultdict

from src.tfidf import l2_normalize, term_frequency


def query_vector(query_tokens, idf):
    """Vektor query dengan pembobotan sama; term di luar vocabulary diabaikan."""
    tf = term_frequency([t for t in query_tokens if t in idf])
    return l2_normalize({t: w * idf[t] for t, w in tf.items()})


def cosine_scores(q_vec, inverted_index):
    """Skor cosine hanya untuk dokumen yang memuat minimal satu term query.

    Karena vektor sudah dinormalisasi L2, cosine = dot product.
    """
    scores = defaultdict(float)
    for term, q_w in q_vec.items():
        for doc_idx, d_w in inverted_index.get(term, ()):
            scores[doc_idx] += q_w * d_w
    return scores


# ---------------- gabungan (hybrid) ----------------
def normalize_scores(scores, n_docs):
    """Min-max ke rentang [0, 1] atas seluruh koleksi.

    Dokumen yang tidak ada di `scores` dianggap bernilai 0 (kasus TF-IDF yang
    hanya menghitung dokumen dengan term cocok). Bila semua skor sama,
    hasilnya 0 untuk semua dokumen.
    """
    values = list(scores.values())
    if len(scores) < n_docs:
        values.append(0.0)
    if not values:
        return {}
    lo, hi = min(values), max(values)
    if hi == lo:
        return {d: 0.0 for d in scores}
    return {d: (s - lo) / (hi - lo) for d, s in scores.items()}


def hybrid_scores(tfidf_scores, dense_scores, n_docs, alpha=0.5):
    """Skor gabungan: alpha * TF-IDF + (1 - alpha) * semantic.

    Kedua skor dinormalisasi dulu karena skalanya berbeda (cosine TF-IDF dan
    cosine embedding tidak sebanding). Mengembalikan {doc_idx: skor}.
    """
    t = normalize_scores(tfidf_scores, n_docs)
    d = normalize_scores(dense_scores, n_docs)
    return {doc: alpha * t.get(doc, 0.0) + (1 - alpha) * d.get(doc, 0.0)
            for doc in set(t) | set(d)}
