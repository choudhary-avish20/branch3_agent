"""
python edit.py <session_folder> [--model MODEL_NAME] [--min-silence-ms MS]

"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from pydantic import BaseModel, Field


# ---- Duration probing --------------------------------------------------------

def get_duration_ms(video_path: Path) -> int:
    """Uses ffprobe (ships with ffmpeg) to get the exact recording duration."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("ERROR: ffprobe failed to read duration:", file=sys.stderr)
        print(result.stderr, file=sys.stderr)
        sys.exit(1)
    return round(float(result.stdout.strip()) * 1000)


def extract_audio(video_path: Path, audio_path: Path) -> None:
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(audio_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("ERROR: ffmpeg failed to extract audio:", file=sys.stderr)
        print(result.stderr, file=sys.stderr)
        sys.exit(1)


# ---- Rule-based: silence / dead-air detection --------------------------------

def detect_silence_cuts(audio_path: Path, min_silence_ms: int, keep_padding_ms: int) -> List[dict]:
    """
    Returns a list of { start_ms, end_ms, reason } cut candidates for
    silence gaps at least `min_silence_ms` long. `keep_padding_ms` of each
    silence gap is deliberately left in place on either side (natural
    breathing room) rather than removing the entire gap -- cutting a
    silence down to zero tends to feel jarring; a short pause doesn't.
    """
    from pydub import AudioSegment
    from pydub.silence import detect_silence

    audio = AudioSegment.from_wav(str(audio_path))
    # audio.dBFS - 16 is a commonly used pydub default for "quiet enough to
    # count as silence" relative to the clip's own average loudness -- fine
    # as a starting point, worth tuning if it over/under-detects in
    # practice on your recordings.
    silence_ranges = detect_silence(
        audio, min_silence_len=min_silence_ms, silence_thresh=audio.dBFS - 16
    )

    cuts = []
    for start, end in silence_ranges:
        cut_start = start + keep_padding_ms
        cut_end = end - keep_padding_ms
        if cut_end - cut_start >= min_silence_ms // 2:
            cuts.append({"start_ms": cut_start, "end_ms": cut_end, "reason": "dead_air"})

    return cuts


# ---- Semantic cuts via local LLM (Ollama) -------------------------------------

class SemanticCut(BaseModel):
    start_ms: int = Field(description="Start time in ms of the segment to cut.")
    end_ms: int = Field(description="End time in ms of the segment to cut.")
    reason: str = Field(description="Short reason, e.g. 'verbal restart' or 'redundant explanation'.")


class SemanticCuts(BaseModel):
    cuts: List[SemanticCut]


DEFAULT_OLLAMA_URL = "http://localhost:11434"


def _ollama_chat(ollama_url: str, model: str, prompt: str, schema: dict) -> str:
    """POST to Ollama's /api/chat with a JSON schema in `format` -- same
    structured-output pattern used in chat/bot.py and chat/retrieve.py."""
    import urllib.error
    import urllib.request

    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "format": schema,
        "stream": False,
        "options": {"temperature": 0},  # deterministic -- this is a judgment task, not creative generation
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/chat", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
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


def _segments_in_range(transcript: list, start_ms: int, end_ms: int) -> list:
    """Transcript segments that overlap a [start_ms, end_ms) time range."""
    return [
        seg for seg in transcript
        if seg["start_ms"] < end_ms and seg["end_ms"] > start_ms
    ]


def _detect_semantic_cuts_for_step(
    step_segments: list, step_title: str, step_description: str,
    model_name: str, ollama_url: str,
) -> List[dict]:
    """One bounded call per outline step: enough surrounding narration to
    judge restarts/redundancy, without handing the whole video's transcript
    to a small model at once (that's Phase 2's job, not this one)."""
    transcript_lines = [
        f'[{i}] t={seg["start_ms"]}-{seg["end_ms"]}ms: "{seg["text"]}"'
        for i, seg in enumerate(step_segments)
    ]

    prompt = f"""You are reviewing ONE STEP of a screen-recorded software demo's narration
transcript, to find segments worth CUTTING from the final edited video --
specifically:
- Verbal restarts ("wait, let me redo that", "actually, scratch that")
- Redundant re-explanations of something already said EARLIER IN THIS STEP
- False starts or filler that adds no value

Do NOT flag normal narration, even if informal -- only flag things a human
editor would clearly cut. If there is nothing worth cutting, return an
empty list. Do not invent cuts just to have something to report.

STEP TITLE: {step_title}
STEP DESCRIPTION: {step_description}

TRANSCRIPT FOR THIS STEP:
{chr(10).join(transcript_lines)}

Return the exact start_ms/end_ms time range (matching the transcript above)
for each segment worth cutting, with a short reason.
"""

    content = _ollama_chat(ollama_url, model_name, prompt, SemanticCuts.model_json_schema())
    try:
        result = SemanticCuts.model_validate_json(content)
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            f"Local model returned an invalid response for step '{step_title}': {error}"
        ) from error

    step_start = step_segments[0]["start_ms"] if step_segments else 0
    step_end = step_segments[-1]["end_ms"] if step_segments else 0

    cuts = []
    for cut in result.cuts:
        # Guardrail: a small local model can occasionally invent a
        # plausible-looking but out-of-range timestamp. Reject rather than
        # silently trust -- a bad cut is worse than a missed one.
        if cut.start_ms < step_start or cut.end_ms > step_end or cut.end_ms <= cut.start_ms:
            print(
                f"  WARNING: discarding out-of-range cut from model for step "
                f"'{step_title}': {cut.start_ms}-{cut.end_ms}ms (step range "
                f"{step_start}-{step_end}ms)",
                file=sys.stderr,
            )
            continue
        cuts.append({"start_ms": cut.start_ms, "end_ms": cut.end_ms, "reason": cut.reason})
    return cuts


def detect_semantic_cuts(transcript: list, outline: dict, model_name: str, ollama_url: str) -> List[dict]:
    """Runs one local-model call per outline step rather than one call for
    the whole transcript -- bounded context per call, and naturally
    consumes Phase 2's step boundaries rather than re-deriving structure."""
    steps = outline.get("steps", [])
    if not steps:
        raise RuntimeError("outline.json has no steps -- did Phase 2 run successfully?")

    all_cuts: List[dict] = []
    for i, step in enumerate(steps):
        step_segments = _segments_in_range(transcript, step["start_ms"], step["end_ms"])
        if not step_segments:
            continue  # nothing to review for this step, skip the call entirely
        print(f"  Step {i+1}/{len(steps)} ({step.get('title', '')})...")
        all_cuts.extend(
            _detect_semantic_cuts_for_step(
                step_segments, step.get("title", ""), step.get("description", ""),
                model_name, ollama_url,
            )
        )
    return all_cuts


# ---- Merge into a single contiguous timeline ---------------------------------

def merge_into_timeline(total_duration_ms: int, cut_candidates: List[dict]) -> List[dict]:
    """
    Takes overlapping/independent cut candidates from multiple sources and
    produces a single ordered, non-overlapping, gap-free timeline of
    { start_ms, end_ms, action, reason } segments covering the whole
    recording. Overlapping cut candidates are merged into one cut segment.
    """
    if not cut_candidates:
        return [{"start_ms": 0, "end_ms": total_duration_ms, "action": "keep", "reason": None}]

    sorted_cuts = sorted(cut_candidates, key=lambda c: c["start_ms"])

    merged_cuts = []
    for cut in sorted_cuts:
        if merged_cuts and cut["start_ms"] <= merged_cuts[-1]["end_ms"]:
            # Overlaps with the previous cut -- extend it rather than
            # creating a duplicate/overlapping segment. First reason wins;
            # good enough for a v1 audit trail.
            merged_cuts[-1]["end_ms"] = max(merged_cuts[-1]["end_ms"], cut["end_ms"])
        else:
            merged_cuts.append(dict(cut))

    timeline = []
    cursor = 0
    for cut in merged_cuts:
        if cut["start_ms"] > cursor:
            timeline.append({"start_ms": cursor, "end_ms": cut["start_ms"], "action": "keep", "reason": None})
        timeline.append({"start_ms": cut["start_ms"], "end_ms": cut["end_ms"], "action": "cut", "reason": cut["reason"]})
        cursor = cut["end_ms"]

    if cursor < total_duration_ms:
        timeline.append({"start_ms": cursor, "end_ms": total_duration_ms, "action": "keep", "reason": None})

    return timeline


# ---- Main ----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate edit decisions for a recorded demo session.")
    parser.add_argument("session_folder", type=str)
    parser.add_argument(
        "--model", type=str, default="qwen3:1.7b",
        help="Local Ollama model for semantic cut detection (default: phi4-mini)",
    )
    parser.add_argument(
        "--ollama-url", type=str, default=DEFAULT_OLLAMA_URL,
        help=f"Ollama server URL (default: {DEFAULT_OLLAMA_URL})",
    )
    parser.add_argument(
        "--min-silence-ms", type=int, default=700,
        help="Minimum silence duration (ms) to consider dead air (default: 700)",
    )
    parser.add_argument(
        "--keep-padding-ms", type=int, default=200,
        help="Padding (ms) left on each side of a silence cut for natural breathing room (default: 200)",
    )
    args = parser.parse_args()

    session_folder = Path(args.session_folder)
    video_path = session_folder / "recording.webm"
    transcript_path = session_folder / "transcript.json"
    outline_path = session_folder / "outline.json"
    audio_path = session_folder / "_audio_extracted.wav"
    edit_decisions_path = session_folder / "edit_decisions.json"

    for required in [video_path, transcript_path, outline_path]:
        if not required.is_file():
            print(f"ERROR: required file not found: {required}", file=sys.stderr)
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

    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    outline = json.loads(outline_path.read_text(encoding="utf-8"))

    print("Extracting audio for silence detection...")
    extract_audio(video_path, audio_path)

    print("Reading recording duration...")
    total_duration_ms = get_duration_ms(audio_path)

    print("Detecting dead air (rule-based)...")
    silence_cuts = detect_silence_cuts(audio_path, args.min_silence_ms, args.keep_padding_ms)
    print(f"  Found {len(silence_cuts)} silence-based cut candidates.")

    print(f"Detecting semantic cuts via local model '{args.model}' (one call per outline step)...")
    semantic_cuts = detect_semantic_cuts(transcript, outline, args.model, args.ollama_url)
    print(f"  Found {len(semantic_cuts)} semantic cut candidates.")

    all_cuts = silence_cuts + semantic_cuts
    timeline = merge_into_timeline(total_duration_ms, all_cuts)

    with open(edit_decisions_path, "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=2, ensure_ascii=False)

    audio_path.unlink(missing_ok=True)

    kept_ms = sum(s["end_ms"] - s["start_ms"] for s in timeline if s["action"] == "keep")
    cut_ms = sum(s["end_ms"] - s["start_ms"] for s in timeline if s["action"] == "cut")
    print(f"\nDone. Wrote {len(timeline)} segments to {edit_decisions_path}")
    print(
        f"  Keeping ~{kept_ms/1000:.1f}s, cutting ~{cut_ms/1000:.1f}s "
        f"(of {total_duration_ms/1000:.1f}s total)"
    )


if __name__ == "__main__":
    main()