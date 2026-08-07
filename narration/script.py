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


# ---- Groundedness check (post-hoc, no extra model call) ----------------------
# Same regex-derived entity approach as knowledge.py's extract_entities --
# cheap exact-match terms that let us catch a rewrite introducing facts
# absent from the original narration, without a second LLM call.

import re

_IGNORED_ENTITY_WORDS = {
    "about", "after", "before", "choose", "click", "from", "into", "that",
    "their", "then", "these", "this", "using", "with",
}


def extract_entities(text: str, limit: int = 20) -> set:
    candidates = re.findall(r"\b(?:[A-Z][A-Za-z0-9_-]{1,}|[a-z][a-z0-9_-]{4,})\b", text)
    result = set()
    for candidate in candidates:
        normalized = candidate.lower()
        if normalized in _IGNORED_ENTITY_WORDS:
            continue
        result.add(normalized)
        if len(result) == limit:
            break
    return result


def find_ungrounded_entities(original_narration: str, script_text: str) -> set:
    """Entities present in the rewrite but absent from the original narration
    -- a cheap signal for hallucinated detail. Only meaningful when there
    WAS original narration; description-based steps have nothing to check
    the rewrite against, so callers should skip this for those."""
    if not original_narration:
        return set()
    original_entities = extract_entities(original_narration)
    rewritten_entities = extract_entities(script_text)
    return rewritten_entities - original_entities


# ---- Prompt + local LLM call --------------------------------------------------

DEFAULT_OLLAMA_URL = "http://localhost:11434"

# Rough spoken-narration pace used to translate a target duration into a
# target word count for the prompt -- keeps the rewritten script's length
# in the right ballpark for Phase 5/6 re-timing, instead of discovering a
# mismatch after TTS generation.
WORDS_PER_MINUTE = 150


def _ollama_chat(ollama_url: str, model: str, prompt: str, schema: dict) -> str:
    """POST to Ollama's /api/chat with a JSON schema in `format` -- same
    structured-output pattern used in chat/bot.py, chat/retrieve.py, and
    pipeline/edit.py."""
    import urllib.error
    import urllib.request

    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "format": schema,
        "stream": False,
        "options": {"temperature": 0.3},  # slight creativity for natural phrasing, still mostly deterministic
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/chat", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Could not reach Ollama for chat. Is `ollama serve` running and "
            f"`ollama pull {model}` done? ({error.reason})"
        ) from error

    content = result.get("message", {}).get("content")
    if not content:
        raise RuntimeError("Ollama returned an empty chat response.")
    return content


def build_prompt(steps_with_narration: List[dict]) -> str:
    step_blocks = []
    for s in steps_with_narration:
        narration_note = (
            f'ORIGINAL NARRATION: "{s["original_narration"]}"'
            if s["original_narration"]
            else "ORIGINAL NARRATION: (none -- the user didn't say anything during this step)"
        )
        target_words = max(5, round(s["target_duration_hint_ms"] / 1000 / 60 * WORDS_PER_MINUTE))
        step_blocks.append(
            f'STEP {s["step_index"]}: "{s["title"]}"\n'
            f'Description: {s["description"]}\n'
            f'{narration_note}\n'
            f'TARGET LENGTH: approximately {target_words} words '
            f'(so the voiceover fits the original {s["target_duration_hint_ms"]/1000:.1f}s of footage for this step)'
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
- Try to match each step's TARGET LENGTH reasonably closely -- it exists so
  the new voiceover fits the original footage without needing awkward
  speed-ups or freezes downstream. Prioritize clarity over hitting an exact
  count, but don't ignore it either.
- Keep the tone consistent across all steps: clear, friendly, professional,
  as if narrating a product walkthrough.
- Do not add a greeting or sign-off unless the original narration had one.

STEPS:

{joined}
"""


def rewrite_scripts(steps_with_narration: List[dict], model_name: str, ollama_url: str) -> dict:
    prompt = build_prompt(steps_with_narration)
    content = _ollama_chat(ollama_url, model_name, prompt, RewrittenScript.model_json_schema())

    try:
        result = RewrittenScript.model_validate_json(content)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"Local model returned an invalid script response: {error}") from error

    return {s.step_index: s.script_text for s in result.steps}


# ---- Main --------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Rewrite narration into a voiceover script per step.")
    parser.add_argument("session_folder", type=str)
    parser.add_argument(
        "--model", type=str, default="phi4-mini",
        help="Local Ollama model to use (default: phi4-mini)",
    )
    parser.add_argument(
        "--ollama-url", type=str, default=DEFAULT_OLLAMA_URL,
        help=f"Ollama server URL (default: {DEFAULT_OLLAMA_URL})",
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

    import urllib.error
    import urllib.request
    try:
        urllib.request.urlopen(f"{args.ollama_url.rstrip('/')}/api/tags", timeout=5)
    except urllib.error.URLError:
        print(
            f"ERROR: could not reach Ollama at {args.ollama_url}. Start it with `ollama serve`, "
            f"and make sure `ollama pull {args.model}` has been run.",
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

    print(f"Rewriting scripts for {len(steps_with_narration)} step(s) via local model '{args.model}'...")
    rewritten_by_index = rewrite_scripts(steps_with_narration, args.model, args.ollama_url)

    output = []
    flagged_count = 0
    for s in steps_with_narration:
        script_text = rewritten_by_index.get(s["step_index"], s["original_narration"] or s["description"])

        ungrounded = find_ungrounded_entities(s["original_narration"], script_text)
        if ungrounded:
            flagged_count += 1
            print(
                f"  WARNING: step {s['step_index']} ('{s['title']}') rewrite introduces terms "
                f"not present in the original narration: {sorted(ungrounded)} -- review before rendering.",
                file=sys.stderr,
            )

        output.append({
            "step_index": s["step_index"],
            "title": s["title"],
            "script_text": script_text,
            "target_duration_hint_ms": s["target_duration_hint_ms"],
            "had_original_narration": bool(s["original_narration"]),
            "possibly_ungrounded_terms": sorted(ungrounded) if ungrounded else [],
        })

    with open(script_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    no_narration_count = sum(1 for s in output if not s["had_original_narration"])
    print(f"\nDone. Wrote {len(output)} step script(s) to {script_path}")
    if no_narration_count:
        print(f"({no_narration_count} step(s) had no original narration -- description-based script generated instead)")
    if flagged_count:
        print(
            f"({flagged_count} step(s) flagged with possibly ungrounded terms -- "
            f"see 'possibly_ungrounded_terms' in {script_path.name} and warnings above)"
        )


if __name__ == "__main__":
    main()