"""Tahap 4 - TF-IDF manual dan inverted index.

Rumus (sama dengan repo acuan):
    TF(t,d)  = 1 + log10(f(t,d))          bila f > 0, selain itu 0
    IDF(t)   = log10(N / df(t)) + 1
    w(t,d)   = TF(t,d) * IDF(t)
    vektor dokumen dinormalisasi L2

Inverted index menyimpan, untuk setiap term, daftar (dokumen, bobot) sehingga
pencarian (Tahap 5, lihat similarity.py) hanya menyentuh dokumen yang relevan.
"""
import math
from collections import Counter, defaultdict


def term_frequency(tokens):
    """TF berbobot log untuk satu dokumen: {term: 1 + log10(f)}."""
    return {t: 1 + math.log10(f) for t, f in Counter(tokens).items()}


def document_frequency(docs_tokens):
    """df: jumlah dokumen yang memuat tiap term."""
    df = Counter()
    for tokens in docs_tokens:
        df.update(set(tokens))
    return df


def inverse_document_frequency(df, n_docs):
    return {t: math.log10(n_docs / d) + 1 for t, d in df.items()}


def l2_normalize(vec):
    norm = math.sqrt(sum(w * w for w in vec.values()))
    return {t: w / norm for t, w in vec.items()} if norm else {}


def build_vectors(docs_tokens, idf):
    """Vektor TF-IDF ternormalisasi untuk semua dokumen."""
    vectors = []
    for tokens in docs_tokens:
        tf = term_frequency(tokens)
        vectors.append(l2_normalize({t: w * idf[t] for t, w in tf.items()}))
    return vectors


def build_inverted_index(vectors):
    """Inverted index: term -> [(doc_index, bobot), ...]."""
    index = defaultdict(list)
    for doc_idx, vec in enumerate(vectors):
        for term, w in vec.items():
            index[term].append((doc_idx, w))
    return dict(index)
