"""
outline.py

Phase 2 of the pipeline (see ROADMAP.md): infers the overall objective and a
structured, time-bounded step outline from the transcript + normalized event
log of a recorded demo session.

Usage:
    export GEMINI_API_KEY=your_key_here   (only needed for --provider gemini)
    python outline.py <session_folder> [--provider gemini|ollama] [--model MODEL_NAME]

Input:
    <session_folder>/transcript.json    (from transcribe.py, Phase 1)
    <session_folder>/event-log.json     (from the Chrome extension, Phase 0)

Output:
    <session_folder>/outline.json
    Shape: {
      "objective": str,
      "steps": [
        { "title": str, "description": str, "start_ms": int, "end_ms": int,
          "related_event_indices": [int, ...] }
      ]
    }

Requires:
    pip install -r requirements.txt   (installs google-genai, pydantic, ollama)

PROVIDER CHOICE: see EXPERIMENTS.md Track A for the comparison methodology.
Defaults to Gemini (`gemini-2.5-flash`); pass --provider ollama to test a
local model instead (default `qwen2.5:1.5b`, override with --model). Both
paths use the exact same prompt and Outline schema -- see llm_provider.py.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "chat") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "chat"))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv(ROOT_DIR / ".env")

from chat.llm_provider import generate_structured


# ---- Output schema ------------------------------------------------------------
# Passed directly to Gemini's structured-output config so the model is
# constrained to return exactly this shape -- no manual JSON-parsing
# fragility, no "the model added a preamble before the JSON" problem.

class Step(BaseModel):
    title: str = Field(description="Short title for this step, a few words.")
    description: str = Field(
        description="1-2 sentence description of what this step accomplishes."
    )
    start_ms: int = Field(description="Start time of this step, in milliseconds.")
    end_ms: int = Field(description="End time of this step, in milliseconds.")
    related_event_indices: List[int] = Field(
        description=(
            "Indices (matching the numbered EVENT LOG in the prompt) of the "
            "events that belong to this step."
        )
    )


class Outline(BaseModel):
    objective: str = Field(
        description="One or two sentences describing the overall goal of this demo/tutorial."
    )
    steps: List[Step]


# ---- Prompt construction --------------------------------------------------------

def element_label(el: Optional[dict]) -> str:
    if not el:
        return "an element"
    label = el.get("ariaLabel") or el.get("text") or el.get("testId") or el.get("tag")
    tag = el.get("tag", "")
    return f'{tag} "{label}"' if label else tag


def describe_event(index: int, event: dict) -> Optional[str]:
    """
    Converts one raw event-log entry into a short, human-readable line for
    the prompt. Returns None for event types not worth describing
    individually -- e.g. scroll position is positional noise the LLM
    doesn't need for inferring objective/steps.
    """
    t = event["timestamp"]
    etype = event["type"]
    payload = event.get("payload", {})

    if etype == "click":
        return f'[{index}] t={t}ms CLICK on {element_label(payload.get("element"))}'
    if etype == "input":
        value = payload.get("value", "")
        return f'[{index}] t={t}ms TYPED "{value}" into {element_label(payload.get("element"))}'
    if etype == "navigation":
        return (
            f'[{index}] t={t}ms NAVIGATED to "{payload.get("title", "")}" '
            f'({payload.get("url", "")})'
        )
    if etype == "focus":
        return f'[{index}] t={t}ms FOCUSED {element_label(payload.get("element"))}'
    return None


def build_prompt(transcript: list, events: list) -> str:
    event_lines = []
    for i, event in enumerate(events):
        line = describe_event(i, event)
        if line:
            event_lines.append(line)

    transcript_lines = [
        f'[t={seg["start_ms"]}-{seg["end_ms"]}ms] "{seg["text"]}"' for seg in transcript
    ]

    return f"""You are analyzing a screen recording of someone demoing a software product.
You are given two sources of information about the SAME recording, both
timestamped in milliseconds from the start of the recording:

1. NARRATION TRANSCRIPT (what the person said):
{chr(10).join(transcript_lines) if transcript_lines else "(no narration detected)"}

2. EVENT LOG (what the person actually did on screen):
{chr(10).join(event_lines) if event_lines else "(no events detected)"}

Using BOTH sources together, infer:
- The overall objective of this demo (what is it teaching or showing?).
- A structured, ordered list of steps, each covering a coherent chunk of
  the recording. Each step needs: a short title, a 1-2 sentence
  description, a start_ms/end_ms time range, and the indices (matching the
  numbered EVENT LOG above) of the events that belong to that step.

Cover the entire duration of the recording across your steps -- no large
unexplained gaps between steps. Prefer 3-8 steps for a typical short demo;
don't over-fragment trivial actions into separate steps, and don't merge
genuinely distinct actions into one step just to keep the count low.
"""


# ---- Main ------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a structured outline from a recorded demo session."
    )
    parser.add_argument(
        "session_folder", type=str, help="Path to the session folder"
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="gemini",
        choices=["gemini", "ollama"],
        help="Which LLM provider to use (default: gemini). See EXPERIMENTS.md.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name (default depends on --provider: gemini-2.5-flash or qwen2.5:1.5b)",
    )
    args = parser.parse_args()

    session_folder = Path(args.session_folder)
    transcript_path = session_folder / "transcript.json"
    event_log_path = session_folder / "event-log.json"
    outline_path = session_folder / "outline.json"

    if not transcript_path.is_file():
        print(f"ERROR: transcript.json not found in {session_folder}", file=sys.stderr)
        sys.exit(1)
    if not event_log_path.is_file():
        print(f"ERROR: event-log.json not found in {session_folder}", file=sys.stderr)
        sys.exit(1)

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_KEY")
    if args.provider == "gemini" and not api_key:
        print(
            "ERROR: GEMINI_API_KEY environment variable not set.\n"
            "  export GEMINI_API_KEY=your_key_here",
            file=sys.stderr,
        )
        sys.exit(1)

    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    events = json.loads(event_log_path.read_text(encoding="utf-8"))

    prompt = build_prompt(transcript, events)

    print(f"Calling {args.provider} ({args.model or '(default model)'})...")
    outline = generate_structured(prompt, Outline, provider=args.provider, model=args.model)

    with open(outline_path, "w", encoding="utf-8") as f:
        json.dump(outline, f, indent=2, ensure_ascii=False)

    print(f"Done. Wrote outline with {len(outline.get('steps', []))} steps to {outline_path}")
    print(f"\nObjective: {outline.get('objective', '')}")


if __name__ == "__main__":
    main()