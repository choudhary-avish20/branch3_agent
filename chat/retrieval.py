"""
retrieval.py

Phase 7 (see ROADMAP.md / EXPERIMENTS.md Track C): real retrieval,
replacing chat_agent.py's original full-context-stuffing approach. Ranks
kb_index.json's steps against a question using BM25 (keyword-based
relevance scoring) and returns only the top N most relevant steps, instead
of sending every step's content on every single question.

LIVES IN backend/ RATHER THAN pipeline/: even though this is conceptually
"Phase 7's retrieval strategy," the actual ranking has to happen at
QUERY time (per question), not at index-build time -- so it's invoked
directly from chat_agent.py (Phase 8), which is why it's colocated here
rather than in the one-shot pipeline scripts.

WHY BM25, NOT EMBEDDINGS: per the "don't reach for a vector DB before
confirming it's needed" principle already established for this project --
BM25 is a simple, well-understood keyword-relevance algorithm needing no
embedding model, no vector store, no training step. Escalate to real
embeddings only if BM25 proves too imprecise once tested against real
questions on a real (larger) knowledge base.

Requires:
    pip install rank_bm25
"""

from typing import List


def _tokenize(text: str) -> List[str]:
    return text.lower().split()


def select_relevant_chunks(question: str, kb_entries: list, top_n: int = 3) -> list:
    """
    Returns the top_n most relevant kb_entries for the given question,
    ranked by BM25 score against each entry's title + content. If there
    are fewer than top_n entries total, returns everything unranked --
    there's no point doing relevance ranking on a 2-step video.

    Output preserves the ORIGINAL step order (not score order) -- reads
    more naturally in the prompt and avoids implying a false ordering.
    """
    if len(kb_entries) <= top_n:
        return kb_entries

    from rank_bm25 import BM25Okapi

    corpus = [_tokenize(f'{e["title"]} {e["content"]}') for e in kb_entries]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(_tokenize(question))

    ranked_indices = sorted(range(len(kb_entries)), key=lambda i: scores[i], reverse=True)
    top_indices = sorted(ranked_indices[:top_n])  # restore original order
    return [kb_entries[i] for i in top_indices]