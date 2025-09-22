import os
import json
import glob
import re
from pathlib import Path
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
import networkx as nx
from networkx.readwrite import gpickle

import pickle
from tqdm import tqdm

SOPS_DIR = "sops"
META_PATH = "data/sop_metadata.json"
MODEL_NAME = "all-MiniLM-L6-v2"
EMB_BATCH = 32
INDEX_DIR = "indexes"


def parse_markdown_sections(md_text):
    sections = {}
    current = None
    lines = md_text.splitlines()
    for line in lines:
        m = re.match(r"^##\s+(.+)", line)
        if m:
            current = m.group(1).strip().upper()
            sections[current] = ""
        elif current:
            sections[current] += line + "\n"
    return sections


def build():
    os.makedirs(INDEX_DIR, exist_ok=True)
    model = SentenceTransformer(MODEL_NAME)
    docs = []
    doc_meta = []
    kg = nx.DiGraph()

    meta = {}
    if os.path.exists(META_PATH):
        with open(META_PATH) as f:
            meta = json.load(f)

    for md_path in glob.glob(os.path.join(SOPS_DIR, "*.md")):
        sid = Path(md_path).stem
        with open(md_path, "r", encoding="utf8") as f:
            text = f.read()
        title_match = re.search(r"^#\s+(.+)", text, re.MULTILINE)
        title = title_match.group(1).strip() if title_match else sid
        sections = parse_markdown_sections(text)
        for sec_name, sec_text in sections.items():
            section_id = f"{sid}::{sec_name}"
            docs.append(sec_text.strip())
            doc_meta.append({"section_id": section_id, "sop": sid,
                            "section_name": sec_name, "title": title})
            kg.add_node(section_id, text=sec_text.strip(),
                        title=title, sop=sid, section=sec_name)
            refs = re.findall(r"(SOP-\d{3})", sec_text)
            for r in refs:
                kg.add_edge(section_id, f"{r}::PROCEDURE")

    tokenized = [d.split() for d in docs]
    bm25 = BM25Okapi(tokenized)

    embeddings = model.encode(
        docs, batch_size=EMB_BATCH, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    faiss.normalize_L2(embeddings)
    index.add(embeddings)

    with open(os.path.join(INDEX_DIR, "doc_meta.pkl"), "wb") as f:
        pickle.dump(doc_meta, f)
    faiss.write_index(index, os.path.join(INDEX_DIR, "faiss.index"))
    np.save(os.path.join(INDEX_DIR, "embeddings.npy"), embeddings)
    with open(os.path.join(INDEX_DIR, "bm25.pkl"), "wb") as f:
        pickle.dump(bm25, f)
    # nx.write_gpickle(kg, os.path.join(INDEX_DIR, "kg.gpickle"))
    gpickle.write_gpickle(kg, os.path.join(INDEX_DIR, "kg.gpickle"))
    print("Indexing complete. Saved to", INDEX_DIR)


if __name__ == "__main__":
    build()
