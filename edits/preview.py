"""
python preview_cut.py <session_folder>
Requires:
    ffmpeg on PATH
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Tuple, List


def ms_to_sec(ms: int) -> float:
    return ms / 1000.0


def build_filter_complex(keep_segments: list) -> Tuple[str, List[str]]:
    """
    Builds an ffmpeg filter_complex graph that trims each "keep" segment
    from the input and concatenates them, for both video and audio tracks
    together (so they stay in sync through the cuts).
    """
    parts = []
    labels = []

    for i, seg in enumerate(keep_segments):
        start = ms_to_sec(seg["start_ms"])
        end = ms_to_sec(seg["end_ms"])
        v_label = f"v{i}"
        a_label = f"a{i}"
        parts.append(
            f"[0:v]trim=start={start}:end={end},setpts=PTS-STARTPTS[{v_label}];"
            f"[0:a]atrim=start={start}:end={end},asetpts=PTS-STARTPTS[{a_label}]"
        )
        labels.append(f"[{v_label}][{a_label}]")

    concat_inputs = "".join(labels)
    parts.append(f"{concat_inputs}concat=n={len(keep_segments)}:v=1:a=1[outv][outa]")

    return ";".join(parts), ["-map", "[outv]", "-map", "[outa]"]


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python preview_cut.py <session_folder>", file=sys.stderr)
        sys.exit(1)

    session_folder = Path(sys.argv[1])
    video_path = session_folder / "recording.webm"
    decisions_path = session_folder / "edit_decisions.json"
    output_path = session_folder / "preview_cut.mp4"

    if not video_path.is_file():
        print(f"ERROR: recording.webm not found in {session_folder}", file=sys.stderr)
        sys.exit(1)
    if not decisions_path.is_file():
        print(f"ERROR: edit_decisions.json not found in {session_folder}", file=sys.stderr)
        sys.exit(1)

    decisions = json.loads(decisions_path.read_text(encoding="utf-8"))
    keep_segments = [d for d in decisions if d["action"] == "keep"]

    if not keep_segments:
        print("ERROR: no 'keep' segments in edit_decisions.json -- nothing to render.", file=sys.stderr)
        sys.exit(1)

    filter_complex, map_args = build_filter_complex(keep_segments)

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-filter_complex", filter_complex,
        *map_args,
        str(output_path),
    ]

    print(f"Rendering naive cut preview from {len(keep_segments)} kept segment(s)...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("ERROR: ffmpeg failed:", file=sys.stderr)
        print(result.stderr, file=sys.stderr)
        sys.exit(1)

    print(f"Done. Wrote preview to {output_path}")


if __name__ == "__main__":
    main()