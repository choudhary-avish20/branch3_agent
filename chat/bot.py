"""
chat_agent.py

Phase 8 of the pipeline (see ROADMAP.md): a small FastAPI server that
answers questions about a recorded session's final video, returning both an
answer and a timestamp to seek to.

Usage:
    export GEMINI_API_KEY=your_key_here   (only needed for --provider gemini)
    python chat_agent.py <session_folder> [--port PORT] [--top-n N] [--no-retrieval]
                         [--provider gemini|ollama] [--model MODEL_NAME]

Then:
    POST http://localhost:8000/ask
    { "question": "..." }
    ->
    { "answer": "...", "seek_to_ms": int, "matched_step_index": int|null }

Input:
    <session_folder>/kb_index.json   (Phase 7)

RETRIEVAL STRATEGY (see EXPERIMENTS.md Track C): uses BM25 keyword-based
retrieval (retrieval.py) to select only the top --top-n (default 3) most
relevant steps per question. Pass --no-retrieval to fall back to full-
context behavior for direct comparison.

PROVIDER CHOICE (see EXPERIMENTS.md Track A): supports --provider
gemini|ollama via llm_provider.py, same as Phases 2-4. That module lives
in ../pipeline/ (a sibling directory), not duplicated into backend/ --
see the sys.path adjustment below.

SCOPE: single session per server process -- the session folder is fixed at
startup via CLI arg. Multi-session/multi-video serving is out of scope for
this prototype (see ROADMAP.md's "explicitly out of scope" section).

Requires:
    pip install -r requirements.txt   (fastapi, uvicorn, google-genai, pydantic, rank_bm25, ollama)
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import uvicorn

from retrieval import select_relevant_chunks

# llm_provider.py lives in ../pipeline/ (shared across Phases 2-4 and here)
# rather than duplicated into backend/ -- this keeps exactly one copy to
# maintain instead of two that could silently drift apart.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from llm_provider import generate_structured


# ---- Request/response models (the public API contract) -----------------------

class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    seek_to_ms: int
    matched_step_index: Optional[int] = None


# ---- LLM output schema (internal -- what we ask Gemini to return) ------------

class AgentAnswer(BaseModel):
    answer: str = Field(
        description="A direct, helpful answer to the user's question, based ONLY on the provided video content."
    )
    matched_step_index: Optional[int] = Field(
        description=(
            "The step_index of the step this answer is primarily grounded in, "
            "or null if the question isn't covered by the video content at all."
        )
    )
    covered_by_video: bool = Field(
        description="True if the video content actually addresses this question; false if it's unrelated or not covered."
    )


# ---- Globals populated at startup (see main()) --------------------------------

app = FastAPI(title="Demo Video Chat Agent")

# CORS: the frontend (Phase 9) is a plain HTML file, likely opened directly
# via file:// or served from a different local port than this API -- without
# this, the browser silently blocks fetch() calls to this server. Wide open
# (allow all origins) is fine for a local single-user prototype.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

kb_entries: List[dict] = []
PROVIDER = "gemini"
MODEL_NAME: Optional[str] = None
session_folder_path: Optional[Path] = None
RETRIEVAL_TOP_N = 3
RETRIEVAL_ENABLED = True


def build_prompt(question: str, entries: List[dict]) -> str:
    chunks = []
    for entry in entries:
        chunks.append(
            f'STEP {entry["step_index"]}: "{entry["title"]}" '
            f'(video {entry["final_start_ms"]}-{entry["final_end_ms"]}ms)\n'
            f'{entry["content"]}'
        )
    joined = "\n\n".join(chunks)

    return f"""You are a helpful assistant answering questions about a software demo
video, based ONLY on the video's actual content below. Do not use outside
knowledge about the product being demoed -- only what's explicitly stated
in these steps.

VIDEO CONTENT (in order):

{joined}

USER QUESTION: "{question}"

Answer directly and concisely. Identify which step (by step_index) your
answer is primarily grounded in. If the question isn't actually addressed
by the video content above, say so honestly (don't guess or use outside
knowledge) and set covered_by_video to false.
"""


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if not kb_entries:
        raise HTTPException(status_code=500, detail="Knowledge base is empty -- did Phase 7 run successfully?")

    if RETRIEVAL_ENABLED:
        relevant_entries = select_relevant_chunks(request.question, kb_entries, top_n=RETRIEVAL_TOP_N)
        print(
            f"[retrieval] {len(relevant_entries)}/{len(kb_entries)} step(s) selected "
            f"for: \"{request.question}\""
        )
    else:
        relevant_entries = kb_entries  # original full-context behavior, for comparison

    prompt = build_prompt(request.question, relevant_entries)

    result = generate_structured(prompt, AgentAnswer, provider=PROVIDER, model=MODEL_NAME)

    if not result.get("covered_by_video", True) or result.get("matched_step_index") is None:
        # Not covered by the video -- no meaningful seek target exists.
        # 0 (start of video) is a more honest default than inventing a
        # timestamp with no real grounding.
        return AskResponse(answer=result["answer"], seek_to_ms=0, matched_step_index=None)

    matched_index = result["matched_step_index"]
    # NOTE: look up the matched step in the FULL kb_entries, not just
    # relevant_entries -- the model's matched_step_index is always a real
    # step_index regardless of which subset it saw, so this lookup must
    # not be restricted to the retrieved subset.
    matched_entry = next((e for e in kb_entries if e["step_index"] == matched_index), None)
    seek_to_ms = matched_entry["final_start_ms"] if matched_entry else 0

    return AskResponse(
        answer=result["answer"],
        seek_to_ms=seek_to_ms,
        matched_step_index=matched_index,
    )


@app.get("/health")
def health():
    return {"status": "ok", "steps_loaded": len(kb_entries)}


@app.get("/video")
def get_video():
    """
    Streams final_video.mp4 for the frontend's <video> element. FileResponse
    supports HTTP range requests, which the browser needs for smooth
    seeking/scrubbing rather than always loading the whole file from byte 0.
    """
    if session_folder_path is None:
        raise HTTPException(status_code=500, detail="Server not initialized with a session folder.")
    video_path = session_folder_path / "final_video.mp4"
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="final_video.mp4 not found -- run render.py first.")
    return FileResponse(video_path, media_type="video/mp4")


@app.get("/steps")
def get_steps():
    """
    Exposes the step list (title + timestamps) so the frontend can render
    chapter markers, not just answer chat questions.
    """
    return {"steps": kb_entries}


def main() -> None:
    global kb_entries, session_folder_path, RETRIEVAL_TOP_N, RETRIEVAL_ENABLED, PROVIDER, MODEL_NAME

    parser = argparse.ArgumentParser(description="Run the chat agent server for a recorded session.")
    parser.add_argument("session_folder", type=str)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--top-n", type=int, default=3,
        help="Number of most-relevant steps to retrieve per question (default: 3). See EXPERIMENTS.md Track C.",
    )
    parser.add_argument(
        "--no-retrieval", action="store_true",
        help="Disable retrieval, falling back to full-context stuffing (for direct comparison).",
    )
    parser.add_argument(
        "--provider", type=str, default="gemini", choices=["gemini", "ollama"],
        help="Which LLM provider to use (default: gemini). See EXPERIMENTS.md Track A.",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Model name (default depends on --provider: gemini-2.5-flash or qwen2.5:1.5b)",
    )
    args = parser.parse_args()

    session_folder_path = Path(args.session_folder)
    kb_path = session_folder_path / "kb_index.json"
    RETRIEVAL_TOP_N = args.top_n
    RETRIEVAL_ENABLED = not args.no_retrieval
    PROVIDER = args.provider
    MODEL_NAME = args.model

    if not kb_path.is_file():
        print(f"ERROR: kb_index.json not found in {session_folder_path}", file=sys.stderr)
        sys.exit(1)

    if PROVIDER == "gemini" and not os.environ.get("GEMINI_API_KEY"):
        print("ERROR: GEMINI_API_KEY environment variable not set.", file=sys.stderr)
        sys.exit(1)

    kb_entries = json.loads(kb_path.read_text(encoding="utf-8"))

    print(f"Loaded {len(kb_entries)} step(s) from {kb_path}")
    print(
        f"Retrieval: {'DISABLED (full-context stuffing)' if not RETRIEVAL_ENABLED else f'top-{RETRIEVAL_TOP_N} BM25'}"
    )
    print(f"LLM provider: {PROVIDER} ({MODEL_NAME or '(default model)'})")
    print(f"Starting server on http://localhost:{args.port} ...")
    uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()