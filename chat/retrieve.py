"""Query-time retrieval for a session's local knowledge base (Phase 7).

`knowledge.py` builds kb.sqlite3 (chunks + Ollama embeddings). This module
is the missing other half: given a user question, embed it with the same
model, score every stored chunk with a hybrid of cosine similarity + exact
entity-match, and return only the top-k most relevant chunks.

This is intentionally NOT a vector database. A single video's index is
10-40 chunks; brute-force cosine similarity over an in-memory numpy array
is sub-millisecond at that scale and avoids a real vector-index dependency
(FAISS/sqlite-vec) that would be solving a scale problem this project
doesn't have. Revisit only if this ever grows to multi-video search.

Usage (as a library):
    from retrieve import retrieve
    chunks = retrieve("how do I reset my password?", session_folder, top_k=5)
"""

from __future__ import annotations

import json
import sqlite3
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_OLLAMA_URL = "http://localhost:11434"

# How much weight an exact entity match (e.g. the question mentions "Settings"
# and a chunk's entities include "Settings") adds on top of cosine similarity.
# Cosine similarity is typically in [0, 1] for normalized embeddings from the
# same model family, so this is a meaningful but not overwhelming boost --
# a strong semantic match can still beat a weak keyword coincidence.
ENTITY_MATCH_BOOST = 0.15


def _embed_query(ollama_url: str, model: str, text: str) -> list[float]:
    """Embed a single query string with the same Ollama model used at index time."""
    payload = json.dumps({"model": model, "input": [text]}).encode("utf-8")
    request = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/embed", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as error:
        raise RuntimeError(
            "Could not reach Ollama for query embedding. Is `ollama serve` running? "
            f"({error.reason})"
        ) from error

    embeddings = result.get("embeddings")
    if not isinstance(embeddings, list) or not embeddings or not embeddings[0]:
        raise RuntimeError("Ollama returned an unexpected embedding response for the query.")
    return embeddings[0]


def _load_index(db_path: Path) -> tuple[str, list[dict[str, Any]], np.ndarray]:
    """Load embedding model name, chunk metadata, and a stacked embedding matrix."""
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        model_row = connection.execute(
            "SELECT value FROM metadata WHERE key = 'embedding_model'"
        ).fetchone()
        if model_row is None:
            raise RuntimeError(f"{db_path} is missing its embedding_model metadata.")
        model = model_row["value"]

        rows = connection.execute("""
            SELECT id, kind, step_index, title, content, entities_json,
                   final_start_ms, final_end_ms, embedding_json
            FROM chunks
        """).fetchall()

    if not rows:
        raise RuntimeError(f"{db_path} has no chunks -- did Phase 7 run successfully?")

    chunks: list[dict[str, Any]] = []
    vectors: list[list[float]] = []
    for row in rows:
        chunks.append({
            "id": row["id"],
            "kind": row["kind"],
            "step_index": row["step_index"],
            "title": row["title"],
            "content": row["content"],
            "entities": json.loads(row["entities_json"]),
            "final_start_ms": row["final_start_ms"],
            "final_end_ms": row["final_end_ms"],
        })
        vectors.append(json.loads(row["embedding_json"]))

    matrix = np.array(vectors, dtype=np.float32)
    return model, chunks, matrix


def _cosine_similarities(query_vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    query_norm = query_vector / (np.linalg.norm(query_vector) + 1e-8)
    matrix_norms = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8)
    return matrix_norms @ query_norm


def _entity_match_score(question: str, entities: list[str]) -> float:
    """1.0 if any of the chunk's entities appear verbatim (case-insensitive) in the question, else 0.0."""
    question_lower = question.lower()
    return 1.0 if any(entity.lower() in question_lower for entity in entities) else 0.0


def retrieve(
    question: str,
    session_folder: Path,
    top_k: int = 5,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> list[dict[str, Any]]:
    """Return the top-k most relevant chunks for `question`, ranked by hybrid score."""
    db_path = Path(session_folder) / "kb.sqlite3"
    if not db_path.is_file():
        raise RuntimeError(f"{db_path} not found -- run knowledge.py first.")

    model, chunks, matrix = _load_index(db_path)
    query_vector = np.array(_embed_query(ollama_url, model, question), dtype=np.float32)

    cosine_scores = _cosine_similarities(query_vector, matrix)
    entity_scores = np.array([_entity_match_score(question, c["entities"]) for c in chunks])
    final_scores = cosine_scores + ENTITY_MATCH_BOOST * entity_scores

    top_k = min(top_k, len(chunks))
    top_indices = np.argsort(-final_scores)[:top_k]

    results = []
    for rank, i in enumerate(top_indices):
        chunk = dict(chunks[int(i)])
        chunk["score"] = float(final_scores[i])
        chunk["rank"] = rank
        results.append(chunk)
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Query a session's local knowledge base.")
    parser.add_argument("session_folder", type=Path)
    parser.add_argument("question", type=str)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    args = parser.parse_args()

    for chunk in retrieve(args.question, args.session_folder, args.top_k, args.ollama_url):
        print(f"[{chunk['score']:.3f}] step {chunk['step_index']} — {chunk['title']}")
        print(f"  {chunk['content'][:120]}...")