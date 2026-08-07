"""Build a local retrieval index for a rendered demo session.

``kb_index.json`` is a small inspectable manifest. ``kb.sqlite3`` contains
the chunks and their local Ollama embeddings.

Usage:
    python knowledge.py <session_folder> [--embedding-model embeddinggemma]
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_EMBEDDING_MODEL = "embeddinggemma"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
MAX_CHUNK_CHARS = 520


def sentence_groups(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Group complete sentences into compact, independently retrievable chunks."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if not sentences:
        return []
    groups: list[str] = []
    current: list[str] = []
    current_length = 0
    for sentence in sentences:
        separator = 1 if current else 0
        if current and current_length + separator + len(sentence) > max_chars:
            groups.append(" ".join(current))
            current, current_length = [], 0
        current.append(sentence)
        current_length += separator + len(sentence)
    if current:
        groups.append(" ".join(current))
    return groups


def extract_entities(text: str, limit: int = 12) -> list[str]:
    """Derive useful exact-match terms without paying for another model call."""
    candidates = re.findall(r"\b(?:[A-Z][A-Za-z0-9_-]{1,}|[a-z][a-z0-9_-]{4,})\b", text)
    ignored = {"about", "after", "before", "choose", "click", "from", "into", "that", "their", "then", "these", "this", "using", "with"}
    result: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        normalized = candidate.lower()
        if normalized in ignored or normalized in seen:
            continue
        seen.add(normalized)
        result.append(candidate)
        if len(result) == limit:
            break
    return result


def build_chunks(manifest: list[dict[str, Any]], outline: dict[str, Any]) -> list[dict[str, Any]]:
    """Create final-video chunks from narration the viewer actually hears.

    Chunks are timestamped from each generated clip's measured duration. A
    sentence group's position within that clip is estimated by text length;
    this gives a far more useful seek target than an entire chapter without
    requiring a second transcription pass in Phase 7.
    """
    outline_by_index = {i: step for i, step in enumerate(outline.get("steps", []))}
    chunks: list[dict[str, Any]] = []
    video_cursor_ms = 0
    for entry in sorted(manifest, key=lambda item: item["step_index"]):
        duration_ms = int(entry["actual_duration_ms"])
        step_start_ms = video_cursor_ms
        step_end_ms = step_start_ms + duration_ms
        video_cursor_ms = step_end_ms
        step = outline_by_index.get(entry["step_index"], {})
        groups = sentence_groups(str(entry.get("script_text", ""))) or [str(step.get("description", "")).strip()]
        groups = [group for group in groups if group]
        if not groups:
            continue
        weights = [max(len(group), 1) for group in groups]
        total_weight = sum(weights)
        cursor_weight = 0
        for group_index, (group, weight) in enumerate(zip(groups, weights)):
            start_ms = step_start_ms + round(duration_ms * cursor_weight / total_weight)
            cursor_weight += weight
            end_ms = step_start_ms + round(duration_ms * cursor_weight / total_weight)
            if group_index == len(groups) - 1:
                end_ms = step_end_ms
            title = str(entry.get("title") or step.get("title") or f"Step {entry['step_index'] + 1}")
            description = str(step.get("description", "")).strip()
            searchable_text = "\n".join(part for part in (title, description, group) if part)
            chunks.append({
                "id": f"step-{entry['step_index']}-chunk-{group_index}", "kind": "narration",
                "step_index": int(entry["step_index"]), "title": title, "content": group,
                "searchable_text": searchable_text, "entities": extract_entities(searchable_text),
                "final_start_ms": start_ms, "final_end_ms": end_ms,
            })
    return chunks


def ollama_embed(ollama_url: str, model: str, texts: list[str]) -> list[list[float]]:
    payload = json.dumps({"model": model, "input": texts}).encode("utf-8")
    request = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/embed", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as error:
        raise RuntimeError(
            "Could not reach Ollama. Start it with `ollama serve`, then download "
            f"the embedding model with `ollama pull {model}`. ({error.reason})"
        ) from error
    except json.JSONDecodeError as error:
        raise RuntimeError("Ollama returned an invalid embedding response.") from error
    embeddings = result.get("embeddings")
    if not isinstance(embeddings, list) or len(embeddings) != len(texts):
        raise RuntimeError("Ollama returned an unexpected number of embeddings.")
    if not all(isinstance(vector, list) and vector for vector in embeddings):
        raise RuntimeError("Ollama returned an empty embedding vector.")
    return embeddings


def create_index(db_path: Path, chunks: list[dict[str, Any]], embeddings: list[list[float]], model: str) -> None:
    if len(chunks) != len(embeddings):
        raise ValueError("Every retrieval chunk must have exactly one embedding.")
    db_path.unlink(missing_ok=True)
    with sqlite3.connect(db_path) as connection:
        connection.executescript("""
            PRAGMA journal_mode = WAL;
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE chunks (
              id TEXT PRIMARY KEY, kind TEXT NOT NULL, step_index INTEGER NOT NULL,
              title TEXT NOT NULL, content TEXT NOT NULL, searchable_text TEXT NOT NULL,
              entities_json TEXT NOT NULL, final_start_ms INTEGER NOT NULL,
              final_end_ms INTEGER NOT NULL, embedding_json TEXT NOT NULL
            );
            CREATE INDEX chunks_seek_index ON chunks(final_start_ms);
        """)
        connection.executemany("INSERT INTO metadata(key, value) VALUES (?, ?)", [("embedding_model", model), ("schema_version", "1")])
        connection.executemany(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (chunk["id"], chunk["kind"], chunk["step_index"], chunk["title"], chunk["content"],
                 chunk["searchable_text"], json.dumps(chunk["entities"]), chunk["final_start_ms"],
                 chunk["final_end_ms"], json.dumps(vector))
                for chunk, vector in zip(chunks, embeddings)
            ],
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a local vector retrieval index for a final demo video.")
    parser.add_argument("session_folder", type=Path)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    args = parser.parse_args()
    session_folder = args.session_folder
    manifest_path = session_folder / "voiceover_manifest.json"
    outline_path = session_folder / "outline.json"
    final_video_path = session_folder / "final_video.mp4"
    index_path = session_folder / "kb_index.json"
    db_path = session_folder / "kb.sqlite3"
    for path in (manifest_path, outline_path, final_video_path):
        if not path.is_file():
            print(f"ERROR: {path.name} not found in {session_folder}", file=sys.stderr)
            raise SystemExit(1)
    chunks = build_chunks(json.loads(manifest_path.read_text(encoding="utf-8")), json.loads(outline_path.read_text(encoding="utf-8")))
    if not chunks:
        print("ERROR: could not create retrieval chunks from the voiceover manifest.", file=sys.stderr)
        raise SystemExit(1)
    print(f"Creating {len(chunks)} local embeddings with {args.embedding_model}...")
    embeddings = ollama_embed(args.ollama_url, args.embedding_model, [chunk["searchable_text"] for chunk in chunks])
    create_index(db_path, chunks, embeddings, args.embedding_model)
    public_chunks = [{key: value for key, value in chunk.items() if key != "searchable_text"} for chunk in chunks]
    index_path.write_text(json.dumps({"embedding_model": args.embedding_model, "chunks": public_chunks}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done. Wrote {len(chunks)} chunks to {index_path.name} and {db_path.name}.")


if __name__ == "__main__":
    main()
