"""Tahap 4 - Membangun indeks TF-IDF (klasik) dan dense vector (Sentence-BERT).

Alur klasik:
    disaster_clean.csv -> preprocessing -> df dan IDF -> vektor TF-IDF (L2)
    -> inverted index -> data/index/index.json

Alur dense:
    disaster_clean.csv -> text_clean -> Sentence-BERT -> vektor (L2)
    -> FAISS IndexFlatIP -> data/index/dense.faiss + dense_meta.json

Jalankan dari root proyek:
    python -m src.build_index                # keduanya (default)
    python -m src.build_index --mode tfidf   # klasik saja
    python -m src.build_index --mode dense   # dense saja
"""
import argparse
import json
import os
import time

import pandas as pd

from src import dense, tfidf
from src.config import (DATA_CSV, DENSE_INDEX_FILE, DENSE_META_FILE,
                        EMBED_MODEL, INDEX_DIR, TEXT_COLUMN)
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


# ---------------- dense vector index ----------------
def build_dense_index(csv_path=DATA_CSV, model_name=EMBED_MODEL, model=None, df=None):
    """Bangun indeks FAISS dari kolom teks.

    Urutan vektor = urutan baris CSV, sama dengan nomor dokumen pada inverted
    index. `doc_ids` disimpan untuk memastikan indeks masih sinkron dengan CSV.
    """
    if df is None:
        df = pd.read_csv(csv_path)
    model = model if model is not None else dense.load_model(model_name)
    embeddings = dense.encode(model, df[TEXT_COLUMN].tolist())
    return {
        "faiss": dense.build_faiss_index(embeddings),
        "model_name": model_name,
        "n_docs": len(df),
        "dim": int(embeddings.shape[1]),
        "doc_ids": [int(d) for d in df["doc_id"]],
    }


def save_dense_index(data, path=DENSE_INDEX_FILE, meta_path=DENSE_META_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dense.save_faiss_index(data["faiss"], path)
    meta = {k: data[k] for k in ("model_name", "n_docs", "dim", "doc_ids")}
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f)


def load_dense_index(path=DENSE_INDEX_FILE, meta_path=DENSE_META_FILE):
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    meta["faiss"] = dense.load_faiss_index(path)
    return meta


def summarize_dense(data):
    """Ringkasan indeks dense untuk dicetak di terminal."""
    return "\n".join([
        f"Dokumen            : {data['n_docs']}",
        f"Model embedding    : {data['model_name']}",
        f"Dimensi vektor     : {data['dim']}",
        f"Vektor di FAISS    : {data['faiss'].ntotal}",
    ])


def main(mode="all"):
    if mode in ("tfidf", "all"):
        start = time.perf_counter()
        data = build_index()
        save_index(data)
        print(summarize(data))
        print(f"Waktu bangun indeks TF-IDF: {time.perf_counter() - start:.2f} detik")
        print("Indeks disimpan ke", INDEX_FILE)
    if mode in ("dense", "all"):
        start = time.perf_counter()
        data = build_dense_index()
        save_dense_index(data)
        print(summarize_dense(data))
        print(f"Waktu bangun indeks dense: {time.perf_counter() - start:.2f} detik")
        print("Indeks disimpan ke", DENSE_INDEX_FILE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bangun indeks pencarian.")
    parser.add_argument("--mode", choices=("tfidf", "dense", "all"), default="all")
    main(parser.parse_args().mode)
