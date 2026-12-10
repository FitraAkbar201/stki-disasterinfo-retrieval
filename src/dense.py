"""Tahap 4 - Dense vector index (Sentence-BERT + FAISS).

Pasangan dari tfidf.py: bila tfidf.py membuat vektor *sparse* berbasis kata,
modul ini membuat vektor *dense* berbasis makna.

    teks --(Sentence-BERT)--> vektor 384 dimensi --(L2 normalize)--> FAISS IndexFlatIP

Vektor dinormalisasi L2, sehingga inner product (IP) sama dengan cosine
similarity -- konsisten dengan similarity.py pada jalur TF-IDF.

Catatan desain:
- Yang di-embed adalah `text_clean` (kalimat utuh), BUKAN token hasil stemming.
  Model transformer dilatih pada teks wajar, jadi stopword dan bentuk kata asli
  justru membantu model memahami konteks.
- Dengan 500 dokumen, IndexFlatIP (pencarian eksak) sudah cukup dan tanpa
  perkiraan. IVF/HNSW baru berguna untuk puluhan ribu dokumen ke atas.
- `sentence_transformers` dan `faiss` diimpor saat dipakai (lazy), sehingga
  jalur TF-IDF klasik tetap jalan walau kedua library belum dipasang.
"""
import numpy as np

from src.config import EMBED_MODEL


def load_model(model_name=EMBED_MODEL):
    """Muat model Sentence-BERT (unduh otomatis pada pemakaian pertama)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def normalize_rows(matrix):
    """Normalisasi L2 tiap baris; baris nol dibiarkan nol."""
    matrix = np.asarray(matrix, dtype="float32")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return np.ascontiguousarray(matrix / norms, dtype="float32")


def encode(model, texts, batch_size=64):
    """Embedding (n, dim) float32 ternormalisasi L2.

    `model` cukup punya method `.encode(list_teks)`, sehingga pada pengujian
    bisa diganti encoder tiruan tanpa mengunduh model asli.
    """
    emb = model.encode(list(texts), batch_size=batch_size,
                       show_progress_bar=False)
    return normalize_rows(emb)


# ---------------- FAISS ----------------
def build_faiss_index(embeddings):
    """IndexFlatIP: inner product eksak (= cosine pada vektor unit)."""
    import faiss
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def save_faiss_index(index, path):
    import faiss
    faiss.write_index(index, path)


def load_faiss_index(path):
    import faiss
    return faiss.read_index(path)


def search_faiss(index, query_embedding, k):
    """Kembalikan {doc_idx: cosine} untuk k tetangga terdekat."""
    k = min(k, index.ntotal)
    scores, ids = index.search(query_embedding, k)
    return {int(i): float(s) for i, s in zip(ids[0], scores[0]) if i != -1}


class DenseIndex:
    """Pembungkus indeks FAISS + model encoder untuk query.

    Model dimuat malas (lazy) pada query pertama karena memuat PyTorch dan
    model butuh beberapa detik; halaman web tidak perlu menunggunya saat start
    bila pengguna hanya memakai mode TF-IDF.
    """

    def __init__(self, faiss_index, model_name=EMBED_MODEL, model=None):
        self.faiss_index = faiss_index
        self.model_name = model_name
        self._model = model

    @property
    def model(self):
        if self._model is None:
            self._model = load_model(self.model_name)
        return self._model

    @property
    def n_docs(self):
        return self.faiss_index.ntotal

    def scores(self, query, k=None):
        """Skor cosine {doc_idx: skor} untuk query teks bebas."""
        if not query.strip():
            return {}
        q_emb = encode(self.model, [query])
        return search_faiss(self.faiss_index, q_emb, k or self.n_docs)
