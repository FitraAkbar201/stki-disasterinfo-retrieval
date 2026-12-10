"""Path dan parameter proyek."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(ROOT, "data", "processed", "disaster_clean.csv")
INDEX_DIR = os.path.join(ROOT, "data", "index")
DOCS_DIR = os.path.join(ROOT, "docs")

TEXT_COLUMN = "text_clean"
TOP_K = 10

# ---- Dense retrieval (Sentence-BERT + FAISS) ----
# Dataset berbahasa Inggris -> model kecil dan cepat (384 dimensi).
# Bila ingin query berbahasa Indonesia juga bisa menemukan tweet Inggris, ganti
# ke "paraphrase-multilingual-MiniLM-L12-v2" lalu bangun ulang indeks dense.
EMBED_MODEL = "all-MiniLM-L6-v2"
DENSE_INDEX_FILE = os.path.join(INDEX_DIR, "dense.faiss")
DENSE_META_FILE = os.path.join(INDEX_DIR, "dense_meta.json")

# ---- Mode pencarian ----
SEARCH_MODES = ("tfidf", "semantic", "hybrid")
DEFAULT_MODE = "tfidf"
HYBRID_ALPHA = 0.5          # bobot TF-IDF; bobot semantic = 1 - alpha
DENSE_MIN_SCORE = 0.0       # cosine semantic <= nilai ini dibuang (atur setelah dicoba)

# ---- Tahap 6: RAG & Extractive QA (mengikuti rag_engine.py / app_v2.py dosen) ----
RAG_TOP_K = 5               # jumlah dokumen konteks dari search engine
RAG_MAX_SENTENCES = 3       # jumlah kalimat bukti maksimal pada jawaban ekstraktif
# Generation LLM bersifat opsional; default "none" = Extractive QA tanpa LLM.
LLM_PROVIDER = os.environ.get("STKI_LLM_PROVIDER", "none")   # none | ollama | openai
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = "qwen2.5:3b"
OPENAI_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0.0
LLM_TIMEOUT = 90            # detik
