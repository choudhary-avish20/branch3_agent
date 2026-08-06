"""
script.py

Phase 4 of the pipeline (see ROADMAP.md): rewrites the KEPT narration into a
cleaner, more concise script per step, ready to be voiced in Phase 5.

Usage:
    export GEMINI_API_KEY=your_key_here   (only needed for --provider gemini)
    python script.py <session_folder> [--provider gemini|ollama] [--model MODEL_NAME]

Input:
    <session_folder>/outline.json           (Phase 2 -- step boundaries)
    <session_folder>/edit_decisions.json    (Phase 3 -- keep/cut spans)
    <session_folder>/transcript.json        (Phase 1 -- original narration)

Output:
    <session_folder>/voiceover_script.json
    Shape: [
      { "step_index": int, "title": str, "script_text": str,
        "target_duration_hint_ms": int, "had_original_narration": bool },
      ...
    ]

HOW STEP NARRATION IS ASSEMBLED: for each step in outline.json, we collect
the transcript segments that (a) fall within that step's time range AND
(b) overlap a "keep" span from edit_decisions.json -- i.e. exactly the
narration that survived Phase 3's cuts. If a step has no surviving
narration at all (e.g. a pure-clicking step with no talking), we tell the
LLM so explicitly and ask it to write a brief, natural description instead,
based on the step's title/description from the outline -- otherwise that
step would end up silent in the final voiceover, which isn't the goal.

target_duration_hint_ms is OUR calculation (total kept duration overlapping
the step), not something we trust the LLM to report -- it's a rough pacing
signal for Phase 5/6, not a hard constraint enforced here.

Requires:
    pip install -r requirements.txt   (google-genai, pydantic, ollama)

PROVIDER CHOICE: see EXPERIMENTS.md Track A. Same prompt/schema either way.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "chat") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "chat"))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv(ROOT_DIR / ".env")

from chat.llm_provider import generate_structured


# ---- LLM output schema -------------------------------------------------------
# The LLM only returns script_text per step -- everything else (timing,
# duration hints) is computed by us in Python, not trusted to the model.

class RewrittenStep(BaseModel):
    step_index: int = Field(description="Matches the step index given in the prompt.")
    script_text: str = Field(description="The rewritten narration script for this step.")


class RewrittenScript(BaseModel):
    steps: List[RewrittenStep]


# ---- Assembling original narration per step ---------------------------------

def get_keep_spans(edit_decisions: list) -> List[tuple]:
    return [
        (d["start_ms"], d["end_ms"])
        for d in edit_decisions
        if d["action"] == "keep"
    ]


def overlaps_any_keep_span(seg_start: int, seg_end: int, keep_spans: List[tuple]) -> bool:
    for keep_start, keep_end in keep_spans:
        if seg_start < keep_end and seg_end > keep_start:
            return True
    return False


def collect_step_narration(step: dict, transcript: list, keep_spans: List[tuple]) -> str:
    matching_segments = [
        seg["text"]
        for seg in transcript
        if seg["start_ms"] < step["end_ms"]
        and seg["end_ms"] > step["start_ms"]
        and overlaps_any_keep_span(seg["start_ms"], seg["end_ms"], keep_spans)
    ]
    return " ".join(matching_segments).strip()


def compute_kept_duration_in_range(start_ms: int, end_ms: int, keep_spans: List[tuple]) -> int:
    total = 0
    for keep_start, keep_end in keep_spans:
        overlap_start = max(start_ms, keep_start)
        overlap_end = min(end_ms, keep_end)
        if overlap_end > overlap_start:
            total += overlap_end - overlap_start
    return total


# ---- Prompt + LLM call --------------------------------------------------------

def build_prompt(steps_with_narration: List[dict]) -> str:
    step_blocks = []
    for s in steps_with_narration:
        narration_note = (
            f'ORIGINAL NARRATION: "{s["original_narration"]}"'
            if s["original_narration"]
            else "ORIGINAL NARRATION: (none -- the user didn't say anything during this step)"
        )
        step_blocks.append(
            f'STEP {s["step_index"]}: "{s["title"]}"\n'
            f'Description: {s["description"]}\n'
            f'{narration_note}'
        )

    joined = "\n\n".join(step_blocks)

    return f"""You are writing a voiceover script for an AI-narrated software demo video,
based on the steps below. For EACH step, write a rewritten narration script:

- If original narration exists, rewrite it to be cleaner and more concise --
  remove filler words, false starts, and rambling -- while preserving every
  technical detail and fact from the original. Do not invent details that
  weren't in the original narration or the step description.
- If there's no original narration for a step, write a brief, natural
  1-2 sentence description of what's happening, based on the step's title
  and description only -- something a viewer would find helpful to hear,
  not just a dry restatement of the title.
- Keep the tone consistent across all steps: clear, friendly, professional,
  as if narrating a product walkthrough.
- Do not add a greeting or sign-off unless the original narration had one.

STEPS:

{joined}
"""


def rewrite_scripts(steps_with_narration: List[dict], provider: str, model: str) -> dict:
    prompt = build_prompt(steps_with_narration)
    result = generate_structured(prompt, RewrittenScript, provider=provider, model=model)
    return {s["step_index"]: s["script_text"] for s in result.get("steps", [])}


# ---- Main --------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Rewrite narration into a voiceover script per step.")
    parser.add_argument("session_folder", type=str)
    parser.add_argument(
        "--provider", type=str, default="gemini", choices=["gemini", "ollama"],
        help="Which LLM provider to use (default: gemini). See EXPERIMENTS.md.",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Model name (default depends on --provider: gemini-2.5-flash or qwen2.5:1.5b)",
    )
    args = parser.parse_args()

    session_folder = Path(args.session_folder)
    outline_path = session_folder / "outline.json"
    decisions_path = session_folder / "edit_decisions.json"
    transcript_path = session_folder / "transcript.json"
    script_path = session_folder / "voiceover_script.json"

    for path in (outline_path, decisions_path, transcript_path):
        if not path.is_file():
            print(f"ERROR: {path.name} not found in {session_folder}", file=sys.stderr)
            sys.exit(1)

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_KEY")
    if args.provider == "gemini" and not api_key:
        print("ERROR: GEMINI_API_KEY environment variable not set.", file=sys.stderr)
        sys.exit(1)

    outline = json.loads(outline_path.read_text(encoding="utf-8"))
    edit_decisions = json.loads(decisions_path.read_text(encoding="utf-8"))
    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))

    keep_spans = get_keep_spans(edit_decisions)
    steps = outline.get("steps", [])

    steps_with_narration = []
    for i, step in enumerate(steps):
        original_narration = collect_step_narration(step, transcript, keep_spans)
        steps_with_narration.append({
            "step_index": i,
            "title": step["title"],
            "description": step["description"],
            "start_ms": step["start_ms"],
            "end_ms": step["end_ms"],
            "original_narration": original_narration,
            "target_duration_hint_ms": compute_kept_duration_in_range(
                step["start_ms"], step["end_ms"], keep_spans
            ),
        })

    print(f"Rewriting scripts for {len(steps_with_narration)} step(s) via {args.provider} ({args.model or '(default model)'})...")
    rewritten_by_index = rewrite_scripts(steps_with_narration, args.provider, args.model)

    output = []
    for s in steps_with_narration:
        script_text = rewritten_by_index.get(s["step_index"], s["original_narration"] or s["description"])
        output.append({
            "step_index": s["step_index"],
            "title": s["title"],
            "script_text": script_text,
            "target_duration_hint_ms": s["target_duration_hint_ms"],
            "had_original_narration": bool(s["original_narration"]),
        })

    with open(script_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    no_narration_count = sum(1 for s in output if not s["had_original_narration"])
    print(f"\nDone. Wrote {len(output)} step script(s) to {script_path}")
    if no_narration_count:
        print(f"({no_narration_count} step(s) had no original narration -- description-based script generated instead)")


if __name__ == "__main__":
    main()