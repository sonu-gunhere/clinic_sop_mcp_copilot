import os
import json
import pickle
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import faiss
import networkx as nx
from networkx.readwrite import gpickle
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import re

INDEX_DIR = "indexes"
DOC_META_PATH = os.path.join(INDEX_DIR, "doc_meta.pkl")
FAISS_PATH = os.path.join(INDEX_DIR, "faiss.index")
BM25_PATH = os.path.join(INDEX_DIR, "bm25.pkl")
KG_PATH = os.path.join(INDEX_DIR, "kg.gpickle")
MODEL_NAME = "all-MiniLM-L6-v2"

# Load prebuilt indexes
if not os.path.exists(FAISS_PATH):
    raise RuntimeError("Indices not built. Run indexer.py first.")

with open(DOC_META_PATH, "rb") as f:
    doc_meta = pickle.load(f)
faiss_index = faiss.read_index(FAISS_PATH)
with open(BM25_PATH, "rb") as f:
    bm25 = pickle.load(f)
# kg = nx.read_gpickle(KG_PATH)
kg = gpickle.read_gpickle(KG_PATH)
model = SentenceTransformer(MODEL_NAME)

app = FastAPI(title="MCP SOP Tools")


class SearchRequest(BaseModel):
    query: str
    k: int = 5


class ReadRequest(BaseModel):
    section_id: str


class WebSearchRequest(BaseModel):
    query: str
    k: int = 5

# Helper: get section text by section_id


def get_section_text(section_id):
    for m in doc_meta:
        if m["section_id"] == section_id:
            return m, m.get("section_name"), m.get("title")
    return None, None, None


@app.post("/tool/sop.search")
def sop_search(req: SearchRequest):
    q = req.query
    k = req.k
    # BM25 candidates
    tokens = q.split()
    bm25_scores = bm25.get_scores(tokens)
    bm25_top_idx = np.argsort(bm25_scores)[::-1][:k]
    bm25_candidates = [(doc_meta[i]["section_id"], float(bm25_scores[i]))
                       for i in bm25_top_idx if bm25_scores[i] > 0]

    # FAISS dense retrieval
    emb = model.encode([q])[0].astype("float32")
    faiss.normalize_L2(emb.reshape(1, -1))
    D, I = faiss_index.search(np.array([emb]), k)
    dense_cands = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0:
            continue
        sid = doc_meta[idx]["section_id"]
        dense_cands.append((sid, float(score)))

    # Merge (simple): prefer dense then bm25 if not dup
    merged = {}
    for sid, score in dense_cands:
        merged[sid] = {"sid": sid, "dense_score": score, "bm25_score": 0.0}
    for sid, score in bm25_candidates:
        if sid in merged:
            merged[sid]["bm25_score"] = score
        else:
            merged[sid] = {"sid": sid, "dense_score": 0.0, "bm25_score": score}

    # Rank by combined score
    results = sorted(merged.values(), key=lambda x: (
        x["dense_score"]*0.7 + x["bm25_score"]*0.3), reverse=True)
    # return excerpts (first 300 chars)
    out = []
    for r in results[:k]:
        meta = next((m for m in doc_meta if m["section_id"] == r["sid"]), None)
        excerpt = ""
        if meta:
            # fetch node text from KG if available
            node = kg.nodes.get(r["sid"], {})
            excerpt = node.get("text", "")[:300]
        out.append({"section_id": r["sid"], "excerpt": excerpt, "scores": {
                   "dense": r["dense_score"], "bm25": r["bm25_score"]}})
    # also add KG neighbors for context
    for item in out:
        neighbors = list(kg.successors(item["section_id"]))[:3]
        item["neighbors"] = neighbors
    return {"query": q, "results": out}


@app.post("/tool/sop.read")
def sop_read(req: ReadRequest):
    sid = req.section_id
    node = kg.nodes.get(sid)
    if not node:
        raise HTTPException(status_code=404, detail="section_id not found")
    return {"section_id": sid, "text": node.get("text", ""), "title": node.get("title"), "sop": node.get("sop"), "section": node.get("section")}


@app.post("/tool/web.search")
def web_search(req: WebSearchRequest):
    # Optional: if SERPER_API_KEY is present, call Serper
    SERPER_KEY = os.environ.get("SERPER_API_KEY")
    if SERPER_KEY:
        import requests
        headers = {"X-API-KEY": SERPER_KEY}
        payload = {"q": req.query, "num": req.k}
        resp = requests.post(
            "https://google.serper.dev/search", json=payload, headers=headers)
        if resp.status_code == 200:
            data = resp.json()
            results = []
            for r in data.get("organic", [])[:req.k]:
                results.append({"title": r.get("title"), "url": r.get(
                    "link"), "snippet": r.get("snippet")})
            return {"query": req.query, "results": results}
        else:
            return {"query": req.query, "results": [], "warning": "Serper returned non-200"}
    else:
        # fallback: return empty list and tell client to rely on SOPs
        return {"query": req.query, "results": [], "warning": "No SERPER_API_KEY configured; web.search is disabled in this environment."}


@app.post("/tool/cite.validate")
def cite_validate(payload: Dict[str, Any]):
    """
    payload: {"text": "answer text", "citations": ["SOP-001::PROCEDURE", "url..."]}
    Checks that each claim / sentence has at least one citation anchor.
    Simple heuristic: checks for SOP IDs or HTTP links mentioned.
    """
    text = payload.get("text", "")
    citations = payload.get("citations", [])
    # sentence splitting (naive)
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    anchors = set()
    for c in citations:
        anchors.add(c)
    # a sentence is considered covered if it contains a known anchor (SOP-xxx or url) or if any citation provided maps to the topical sop section
    coverage = []
    for s in sentences:
        found = False
        for a in anchors:
            if a.lower() in s.lower() or a.startswith("http") and a in s:
                found = True
                break
        coverage.append({"sentence": s, "covered": found})
    # compute coverage %
    cov_pct = sum(
        1 for c in coverage if c["covered"]) / max(1, len(coverage)) * 100
    return {"coverage_pct": cov_pct, "details": coverage}
