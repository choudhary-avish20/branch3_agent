"""
edit.py

Phase 3 of the pipeline (see ROADMAP.md): decides which parts of the
recording to keep vs cut. Pure decision-making -- no video editing happens
here (that's Phase 6).

Two independent sources of cut candidates are combined:

  1. RULE-BASED: dead air / silence, detected directly from the audio
     waveform (pydub), above a configurable duration threshold.
  2. SEMANTIC: an LLM pass over the transcript, flagging verbal restarts
     ("wait, let me redo that"), redundant re-explanations, and false
     starts -- things rule-based silence detection can't catch, since the
     person may talk straight through a mistake with no pause at all.

Usage:
    export GEMINI_API_KEY=your_key_here   (only needed for --provider gemini)
    python edit.py <session_folder> [--provider gemini|ollama] [--model MODEL_NAME] [--min-silence-ms MS]

Input:
    <session_folder>/recording.webm
    <session_folder>/transcript.json
    <session_folder>/outline.json

Output:
    <session_folder>/edit_decisions.json
    Shape: [{ "start_ms": int, "end_ms": int, "action": "keep"|"cut",
              "reason": str|null }, ...]
    Segments are contiguous and cover the entire recording duration -- easy
    for Phase 6 to walk through and apply directly.

Requires:
    pip install -r requirements.txt   (adds pydub, ollama; ffmpeg/ffprobe must be on PATH)

PROVIDER CHOICE: see EXPERIMENTS.md Track A. Only the SEMANTIC cut
detection uses an LLM (and thus supports --provider) -- the rule-based
silence detection above is unaffected either way.
"""

import argparse
import json
import os
import subprocess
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


import re


def get_duration_ms(video_path: Path, audio_path: Optional[Path] = None) -> int:
    """Uses ffprobe / ffmpeg to get the exact recording duration, handling headerless WebM files."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        val = result.stdout.strip()
        if val and val != "N/A":
            try:
                return round(float(val) * 1000)
            except ValueError:
                pass

    if audio_path and audio_path.is_file():
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            val = result.stdout.strip()
            if val and val != "N/A":
                try:
                    return round(float(val) * 1000)
                except ValueError:
                    pass

    cmd = ["ffmpeg", "-i", str(video_path), "-f", "null", "-"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr)
    if match:
        h, m, s = match.groups()
        return round((int(h) * 3600 + int(m) * 60 + float(s)) * 1000)

    print("ERROR: ffprobe/ffmpeg failed to read duration", file=sys.stderr)
    sys.exit(1)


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


# ---- Semantic cuts via LLM ----------------------------------------------------

class SemanticCut(BaseModel):
    start_ms: int = Field(description="Start time in ms of the segment to cut.")
    end_ms: int = Field(description="End time in ms of the segment to cut.")
    reason: str = Field(description="Short reason, e.g. 'verbal restart' or 'redundant explanation'.")


class SemanticCuts(BaseModel):
    cuts: List[SemanticCut]


def detect_semantic_cuts(transcript: list, outline: dict, provider: str, model: str) -> List[dict]:
    transcript_lines = [
        f'[{i}] t={seg["start_ms"]}-{seg["end_ms"]}ms: "{seg["text"]}"'
        for i, seg in enumerate(transcript)
    ]

    prompt = f"""You are reviewing the narration transcript of a screen-recorded software demo,
to find segments worth CUTTING from the final edited video -- specifically:
- Verbal restarts ("wait, let me redo that", "actually, scratch that")
- Redundant re-explanations of something already said
- False starts or filler that adds no value

Do NOT flag normal narration, even if informal -- only flag things a human
editor would clearly cut. If there is nothing worth cutting, return an
empty list. Do not invent cuts just to have something to report.

OBJECTIVE OF THIS DEMO: {outline.get("objective", "")}

TRANSCRIPT:
{chr(10).join(transcript_lines)}

Return the exact start_ms/end_ms time range (matching the transcript above)
for each segment worth cutting, with a short reason.
"""

    result = generate_structured(prompt, SemanticCuts, provider=provider, model=model)
    return [
        {"start_ms": c["start_ms"], "end_ms": c["end_ms"], "reason": c["reason"]}
        for c in result.get("cuts", [])
    ]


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
        "--provider", type=str, default="gemini", choices=["gemini", "ollama"],
        help="Which LLM provider to use for semantic cut detection (default: gemini). See EXPERIMENTS.md.",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Model name (default depends on --provider: gemini-2.5-flash or qwen2.5:1.5b)",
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

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_KEY")
    if args.provider == "gemini" and not api_key:
        print("ERROR: GEMINI_API_KEY environment variable not set.", file=sys.stderr)
        sys.exit(1)

    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    outline = json.loads(outline_path.read_text(encoding="utf-8"))

    print("Reading recording duration...")
    total_duration_ms = get_duration_ms(video_path)

    print("Extracting audio for silence detection...")
    extract_audio(video_path, audio_path)

    print("Detecting dead air (rule-based)...")
    silence_cuts = detect_silence_cuts(audio_path, args.min_silence_ms, args.keep_padding_ms)
    print(f"  Found {len(silence_cuts)} silence-based cut candidates.")

    print(f"Detecting semantic cuts via {args.provider} ({args.model or '(default model)'})...")
    semantic_cuts = detect_semantic_cuts(transcript, outline, args.provider, args.model)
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
