"""Tahap 4 - Membangun indeks TF-IDF dan inverted index.

Alur:
    disaster_clean.csv -> preprocessing -> df dan IDF -> vektor TF-IDF (L2)
    -> inverted index -> data/index/index.json

Jalankan dari root proyek:  python -m src.build_index
"""
import json
import os
import time

import pandas as pd

from src import tfidf
from src.config import DATA_CSV, INDEX_DIR, TEXT_COLUMN
from src.preprocessing import preprocess

INDEX_FILE = os.path.join(INDEX_DIR, "index.json")


def build_index(csv_path=DATA_CSV):
    """Bangun indeks dari CSV; kembalikan {"idf": ..., "index": ..., "n_docs": ...}."""
    df = pd.read_csv(csv_path)
    docs_tokens = [preprocess(text) for text in df[TEXT_COLUMN]]
    df_count = tfidf.document_frequency(docs_tokens)
    idf = tfidf.inverse_document_frequency(df_count, len(docs_tokens))
    vectors = tfidf.build_vectors(docs_tokens, idf)
    return {
        "idf": idf,
        "index": tfidf.build_inverted_index(vectors),
        "n_docs": len(docs_tokens),
    }


def save_index(data, path=INDEX_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"idf": data["idf"], "index": data["index"]}, f)


def load_index(path=INDEX_FILE):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def summarize(data, top_n=5):
    """Ringkasan indeks untuk dicetak di terminal."""
    index, idf = data["index"], data["idf"]
    n_postings = sum(len(p) for p in index.values())
    commonest = sorted(index, key=lambda t: -len(index[t]))[:top_n]
    rarest = sorted(idf, key=lambda t: (-idf[t], t))[:top_n]
    lines = [
        f"Dokumen            : {data['n_docs']}",
        f"Term unik          : {len(idf)}",
        f"Total posting      : {n_postings}",
        f"Term paling umum   : " + ", ".join(f"{t} (df={len(index[t])}, idf={idf[t]:.3f})" for t in commonest),
        f"Term paling langka : " + ", ".join(f"{t} (idf={idf[t]:.3f})" for t in rarest),
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    start = time.perf_counter()
    data = build_index()
    save_index(data)
    print(summarize(data))
    print(f"Waktu bangun indeks: {time.perf_counter() - start:.2f} detik")
    print("Indeks disimpan ke", INDEX_FILE)
