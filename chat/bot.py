"""Chat API and web player for a recorded demo session.

Phase 8 of the pipeline (see ROADMAP.md): a small FastAPI server that
answers questions about a recorded session's final video, returning both an
answer and a timestamp to seek to.

Usage:
    export GEMINI_API_KEY=your_key_here
    python chat/bot.py <session_folder> [--port PORT]

Then:
    POST http://localhost:8000/ask
    { "question": "..." }
    ->
    { "answer": "...", "seek_to_ms": int, "matched_step_index": int|null }
Requires:
    pip install -r requirements.txt   (fastapi, uvicorn, google-genai, pydantic)
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import uvicorn

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4_000)


class AskResponse(BaseModel):
    answer: str
    seek_to_ms: int
    matched_step_index: Optional[int] = None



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



ROOT_DIR = Path(__file__).resolve().parents[1]
UI_PATH = ROOT_DIR / "UI" / "index.html"
load_dotenv(ROOT_DIR / ".env")

app = FastAPI(title="Demo Video Chat Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

kb_entries: list[dict[str, Any]] = []
genai_client = None
MODEL_NAME = "gemini-2.5-flash"
session_folder_path: Optional[Path] = None


def build_prompt(question: str, entries: list[dict[str, Any]]) -> str:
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


def parse_agent_answer(response: Any) -> AgentAnswer:
    """Extract and validate the structured response returned by Gemini."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, AgentAnswer):
        return parsed

    try:
        raw_answer = parsed if parsed is not None else json.loads(response.text)
        return AgentAnswer.model_validate(raw_answer)
    except (AttributeError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError("The model returned an invalid structured answer.") from error


def load_kb_entries(kb_path: Path) -> list[dict[str, Any]]:
    """Load the Phase 7 index and reject malformed entries before serving."""
    try:
        entries = json.loads(kb_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read valid JSON from {kb_path}") from error

    if not isinstance(entries, list):
        raise ValueError("kb_index.json must contain a JSON list.")

    required_fields = {
        "step_index": int,
        "title": str,
        "content": str,
        "final_start_ms": int,
        "final_end_ms": int,
    }
    for position, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"KB entry {position} must be an object.")
        for field, expected_type in required_fields.items():
            value = entry.get(field)
            if not isinstance(value, expected_type) or isinstance(value, bool):
                raise ValueError(f"KB entry {position} has an invalid {field!r}.")
        if entry["final_start_ms"] < 0 or entry["final_end_ms"] < entry["final_start_ms"]:
            raise ValueError(f"KB entry {position} has invalid timestamps.")

    return entries


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if not kb_entries:
        raise HTTPException(status_code=500, detail="Knowledge base is empty -- did Phase 7 run successfully?")
    if genai_client is None:
        raise HTTPException(status_code=503, detail="Chat model is not initialized")

    prompt = build_prompt(request.question, kb_entries)

    try:
        response = genai_client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": AgentAnswer,
            },
        )
        result = parse_agent_answer(response)
    except ValueError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=502, detail="Chat model request failed") from error

    if not result.covered_by_video or result.matched_step_index is None:
        # Not covered by the video -- no meaningful seek target exists.
        # 0 (start of video) is a more honest default than inventing a
        # timestamp with no real grounding.
        return AskResponse(answer=result.answer, seek_to_ms=0, matched_step_index=None)

    matched_index = result.matched_step_index
    matched_entry = next((e for e in kb_entries if e["step_index"] == matched_index), None)
    if matched_entry is None:
        return AskResponse(answer=result.answer, seek_to_ms=0, matched_step_index=None)

    return AskResponse(
        answer=result.answer,
        seek_to_ms=matched_entry["final_start_ms"],
        matched_step_index=matched_index,
    )


@app.get("/health")
def health():
    return {"status": "ok", "steps_loaded": len(kb_entries)}


@app.get("/", include_in_schema=False)
def player_page():
    """Serve the UI with the API, avoiding a separate web-server setup."""
    if not UI_PATH.is_file():
        raise HTTPException(status_code=500, detail="UI/index.html is missing.")
    return FileResponse(UI_PATH, media_type="text/html")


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
    global kb_entries, genai_client, session_folder_path

    parser = argparse.ArgumentParser(description="Run the chat agent server for a recorded session.")
    parser.add_argument("session_folder", type=str)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    session_folder_path = Path(args.session_folder)
    kb_path = session_folder_path / "kb_index.json"

    if not kb_path.is_file():
        print(f"ERROR: kb_index.json not found in {session_folder_path}", file=sys.stderr)
        sys.exit(1)

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY or GEMINI_KEY environment variable not set.", file=sys.stderr)
        sys.exit(1)

    from google import genai
    try:
        kb_entries = load_kb_entries(kb_path)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)

    genai_client = genai.Client(api_key=api_key)

    print(f"Loaded {len(kb_entries)} step(s) from {kb_path}")
    print(f"Open the player at http://localhost:{args.port}/")
    uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
