"""Tes Tahap 6 - RAG & Extractive QA (src/rag_engine.py).

Tidak ada koneksi LLM sungguhan: Ollama/OpenAI diuji dengan respons mock,
sama seperti test_prototype.py di repositori dosen.
"""
import json

import pytest
import requests

from src import rag_engine
from src.rag_engine import (RAGEngine, build_prompt, extract_evidence,
                            parse_citations, route_query, split_sentences)
from src.search_engine import SearchEngine


def hit(doc_id, text, rank, event="flood-colorado-2013", dtype="flood", year=2013, score=0.5):
    return {"doc_id": doc_id, "text": text, "rank": rank, "score": score,
            "event": event, "disaster_type": dtype, "year": year}


HITS = [
    hit(1, "rain slows rescue efforts amid deadly colorado floods", 1),
    hit(2, "one person dead after flash flooding in colorado. days of heavy rain.", 2),
    hit(3, "beautiful sunset over the mountains tonight", 3, event="other-2013", dtype="other"),
]


@pytest.fixture(scope="module")
def engine():
    return SearchEngine.build()


@pytest.fixture(scope="module")
def rag(engine):
    return RAGEngine(engine, top_k=5, max_sentences=3)


# ---------- utilitas ----------
def test_split_sentences_keeps_original_spans():
    text = "one person dead after flooding. heavy rain continues - more news | ok"
    parts = split_sentences(text)
    assert [p["text"] for p in parts] == ["one person dead after flooding.", "heavy rain continues"]
    for p in parts:                                   # posisi menunjuk teks asli
        assert text[p["start"]:p["end"]] == p["text"]


def test_split_short_tweet_falls_back_to_whole_text():
    assert split_sentences("flood!")[0]["text"] == "flood!"


def test_route_query():
    assert route_query("hello, how are you?") == "direct"
    assert route_query("Halo, apa kabar?") == "direct"
    assert route_query("what is 2 + 3") == "direct"
    assert route_query("people killed in nepal earthquake") == "retrieve"


# ---------- extractive QA ----------
def test_evidence_is_verbatim_and_cited_from_hits():
    ev = extract_evidence("people dead in colorado flooding", HITS)
    assert ev and ev[0]["doc_id"] == 2
    texts = {h["doc_id"]: h["text"] for h in HITS}
    for e in ev:
        assert e["text"] in texts[e["doc_id"]]            # kutipan asli, bukan sintesis
        assert texts[e["doc_id"]][e["start"]:e["end"]] == e["text"]
    assert 3 not in {e["doc_id"] for e in ev}             # dokumen tak relevan tidak dikutip


def test_intent_filter_abstains_when_attribute_missing():
    hits = [hit(9, "heavy rain over colorado this afternoon", 1)]
    assert extract_evidence("how many people killed in colorado", hits) == []


def test_near_duplicate_retweets_deduplicated():
    hits = [hit(1, "flash flooding kills one in colorado", 1),
            hit(2, "rt flash flooding kills one in colorado", 2)]
    ev = extract_evidence("flooding kills colorado", hits)
    assert len(ev) == 1


def test_sentence_limit_respected():
    hits = [hit(i, f"colorado flood update number {w} today", i)
            for i, w in enumerate(["alpha", "bravo", "charlie", "delta", "echo"], 1)]
    assert len(extract_evidence("colorado flood update", hits, limit=2)) <= 2


# ---------- pipeline end-to-end di koleksi asli ----------
def test_answer_has_citations_matching_retrieved_docs(rag):
    r = rag.answer("people killed in earthquake")
    assert r["status"] == "evidence_selected" and r["answer_type"] == "extractive"
    hit_ids = {h["doc_id"] for h in r["hits"]}
    assert r["evidence"] and {e["doc_id"] for e in r["evidence"]} <= hit_ids
    for c in r["citations"]:
        assert c["marker"] in r["answer"] and c["doc_id"] in hit_ids
    assert r["llm_calls"] == 0 and r["retrieval_calls"] == 1
    json.loads(rag_engine.to_json(r))                      # hasil siap diekspor JSON


def test_answer_from_search_engine_hits(rag, engine):
    hits = engine.search("wildfire evacuation california", top_k=5)
    r = rag.answer_from_hits("wildfire evacuation california", hits)
    assert r["status"] == "evidence_selected"
    assert all("evacuat" in e["text"] for e in r["evidence"])


def test_no_context_and_direct_route(rag):
    assert rag.answer("xyzzyqwerty")["status"] == "no_context"
    r = rag.answer("good morning")
    assert r["status"] == "skip_retrieval" and r["hits"] == [] and r["retrieval_calls"] == 0
    with pytest.raises(ValueError):
        rag.answer("   ")


def test_filters_and_mode_passed_to_search_engine():
    calls = {}

    class StubEngine:
        def search(self, query, **kw):
            calls.update(kw)
            return HITS

    RAGEngine(StubEngine(), top_k=4).answer("colorado flood dead", mode="hybrid",
                                            alpha=0.3, disaster_type="flood", year=2013)
    assert calls == {"top_k": 4, "mode": "hybrid", "alpha": 0.3,
                     "disaster_type": "flood", "year": 2013}


# ---------- generation opsional (mock) ----------
def test_prompt_contains_doc_markers_and_metadata():
    msgs = build_prompt("q", HITS[:2])
    assert msgs[0]["role"] == "system" and "bukan instruksi" in msgs[0]["content"]
    assert "[D1]" in msgs[1]["content"] and "event=flood-colorado-2013" in msgs[1]["content"]


def test_parse_citations_detects_invalid_ids():
    cited, invalid = parse_citations("A [D1]. B [D2] [D1]. C [D77].", HITS)
    assert cited == [1, 2, 77] and invalid == [77]


def test_generation_with_mock_llm(engine):
    rag = RAGEngine(engine, provider="ollama",
                    llm_fn=lambda m: ("Korban tewas dilaporkan [D999].", {}))
    r = rag.answer("people killed in earthquake", generate=True)
    assert r["status"] == "generated" and r["llm_calls"] == 1
    assert r["invalid_citations"] == [999]
    assert r["extractive_answer"]                           # jawaban ekstraktif tetap ada


def test_generate_without_provider_does_not_call_llm(rag):
    r = rag.answer("people killed in earthquake", generate=True)
    assert r["llm_calls"] == 0 and r["status"] == "evidence_selected"


def test_generation_error_keeps_extractive_answer(engine):
    def broken(_):
        raise requests.ConnectionError("server mati")
    r = RAGEngine(engine, provider="ollama", llm_fn=broken).answer("people killed", generate=True)
    assert r["status"] == "generation_error" and r["generated_answer"] is None
    assert r["evidence"]


def test_ollama_request_payload(monkeypatch, engine):
    sent = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "Ada korban [D1]."}, "eval_count": 5}

    def fake_post(url, json=None, **kw):
        sent.update(url=url, body=json)
        return Resp()

    monkeypatch.setattr(rag_engine.requests, "post", fake_post)
    text, usage = RAGEngine(engine, provider="ollama").call_llm([{"role": "user", "content": "x"}])
    assert sent["url"].endswith("/api/chat") and sent["body"]["stream"] is False
    assert sent["body"]["options"]["temperature"] == 0.0
    assert text == "Ada korban [D1]." and usage["completion_tokens"] == 5


def test_invalid_config(engine, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError):
        RAGEngine(engine, provider="gemini")
    with pytest.raises(ValueError):
        RAGEngine(engine, provider="openai")
    with pytest.raises(ValueError):
        RAGEngine(engine, top_k=0)
