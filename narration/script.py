"""
python script.py <session_folder> [--model MODEL_NAME]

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
load_dotenv(ROOT_DIR / ".env")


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


def rewrite_scripts(steps_with_narration: List[dict], model_name: str, api_key: str) -> dict:
    from google import genai

    prompt = build_prompt(steps_with_narration)

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": RewrittenScript,
        },
    )
    response_text = response.text
    if not response_text:
        raise RuntimeError("Gemini returned an empty response while rewriting the script.")

    result = json.loads(response_text)
    return {s["step_index"]: s["script_text"] for s in result.get("steps", [])}


# ---- Main --------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Rewrite narration into a voiceover script per step.")
    parser.add_argument("session_folder", type=str)
    parser.add_argument(
        "--model", type=str, default="gemini-2.5-flash",
        help="Gemini model to use (default: gemini-2.5-flash)",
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

    # Earlier stages accept GEMINI_KEY, while Gemini's SDK convention is
    # GEMINI_API_KEY. Supporting both keeps the pipeline configuration
    # consistent and lets the client receive the resolved key explicitly.
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_KEY")
    if not api_key:
        print(
            "ERROR: GEMINI_API_KEY or GEMINI_KEY environment variable not set.",
            file=sys.stderr,
        )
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

    print(f"Rewriting scripts for {len(steps_with_narration)} step(s) via {args.model}...")
    rewritten_by_index = rewrite_scripts(steps_with_narration, args.model, api_key)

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
