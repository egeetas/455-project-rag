import json
import numpy as np
import faiss
from sentence_transformers import CrossEncoder

_cross_encoder = None


def _get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _cross_encoder


def load_index(index_path: str, chunks_path: str):
    index = faiss.read_index(index_path)
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    return index, chunks


import re

def retrieve(
    query: str,
    index,
    chunks: list,
    client,
    model: str = "text-embedding-3-small",
    bi_k: int = 20,
    cross_k: int = 5,
    threshold: float = 1.0,
) -> list[dict]:
    # Exact Esas No matching (e.g., 2025/9829 or 2025 / 9829)
    esas_candidates = []
    match = re.search(r'\b(\d{4})\s*/\s*(\d+)\b', query)
    if match:
        esas_no = f"{match.group(1)}/{match.group(2)}"
        esas_candidates = [c for c in chunks if c.get("esasNo") == esas_no]

    # Semantic search candidates
    response = client.embeddings.create(input=query, model=model)
    query_vec = np.array([response.data[0].embedding], dtype="float32")
    faiss.normalize_L2(query_vec)

    distances, indices = index.search(query_vec, bi_k)
    semantic_candidates = [chunks[i] for i in indices[0] if i < len(chunks)]

    # Deduplicate and merge candidates (prioritize exact metadata matches)
    seen = set()
    candidates = []
    for c in esas_candidates:
        c_key = (c.get("esasNo"), c.get("chunk_id"))
        if c_key not in seen:
            seen.add(c_key)
            candidates.append(c)

    for c in semantic_candidates:
        c_key = (c.get("esasNo"), c.get("chunk_id"))
        if c_key not in seen:
            seen.add(c_key)
            candidates.append(c)

    cross_enc = _get_cross_encoder()
    pairs = [[query, c.get("text", "")] for c in candidates]
    scores = cross_enc.predict(pairs)

    # Filter by threshold and add score to the chunk
    filtered_candidates = []
    for score, chunk in zip(scores, candidates):
        if float(score) >= threshold:
            chunk_copy = dict(chunk)
            chunk_copy["_score"] = float(score)
            filtered_candidates.append(chunk_copy)

    ranked = sorted(filtered_candidates, key=lambda x: x["_score"], reverse=True)
    return ranked[:cross_k]

