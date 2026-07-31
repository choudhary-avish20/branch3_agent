"""
render.py

Usage:
    python render.py <session_folder> [--max-speedup FACTOR]

Input:
    <session_folder>/outline.json             (Phase 2 -- step boundaries)
    <session_folder>/edit_decisions.json       (Phase 3 -- keep/cut spans)
    <session_folder>/voiceover_manifest.json   (Phase 5 -- audio per step + durations)
    <session_folder>/recording.webm

"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

def get_keep_spans(edit_decisions: list) -> List[Tuple[int, int]]:
    return [(d["start_ms"], d["end_ms"]) for d in edit_decisions if d["action"] == "keep"]


def get_step_keep_subspans(step_start: int, step_end: int, keep_spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    subspans = []
    for k_start, k_end in keep_spans:
        overlap_start = max(step_start, k_start)
        overlap_end = min(step_end, k_end)
        if overlap_end > overlap_start:
            subspans.append((overlap_start, overlap_end))
    return subspans


def ms_to_sec(ms: int) -> float:
    return ms / 1000.0

def build_step_filter(
    subspans: List[Tuple[int, int]],
    video_duration_ms: int,
    audio_duration_ms: int,
    max_speedup: float,
) -> str:
    """
    Builds the full filter_complex graph for one step: trim+concat the kept
    video subspans, then apply the retiming policy so the resulting video
    stream's duration matches the voiceover audio's duration.
    """
    parts = []
    labels = []
    for i, (start_ms, end_ms) in enumerate(subspans):
        v_label = f"v{i}"
        parts.append(
            f"[0:v]trim=start={ms_to_sec(start_ms)}:end={ms_to_sec(end_ms)},"
            f"setpts=PTS-STARTPTS[{v_label}]"
        )
        labels.append(f"[{v_label}]")

    concat_inputs = "".join(labels)
    parts.append(f"{concat_inputs}concat=n={len(subspans)}:v=1:a=0[concatv]")

    if audio_duration_ms >= video_duration_ms:
        freeze_sec = ms_to_sec(audio_duration_ms - video_duration_ms)
        parts.append(f"[concatv]tpad=stop_mode=clone:stop_duration={freeze_sec}[outv]")
    else:
        needed_speedup = video_duration_ms / audio_duration_ms
        applied_speedup = min(needed_speedup, max_speedup)
        parts.append(f"[concatv]setpts=PTS/{applied_speedup}[sped]")

        sped_duration_ms = video_duration_ms / applied_speedup
        if sped_duration_ms > audio_duration_ms + 5: 
            parts.append(
                f"[sped]trim=start=0:end={ms_to_sec(audio_duration_ms)},"
                f"setpts=PTS-STARTPTS[outv]"
            )
        else:
            parts.append("[sped]copy[outv]")

    return ";".join(parts)


def render_step(
    video_path: Path,
    audio_path: Path,
    subspans: List[Tuple[int, int]],
    video_duration_ms: int,
    audio_duration_ms: int,
    max_speedup: float,
    output_path: Path,
) -> None:
    filter_complex = build_step_filter(subspans, video_duration_ms, audio_duration_ms, max_speedup)

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-filter_complex", filter_complex,
        "-map", "[outv]",
        "-map", "1:a",
        "-c:v", "libx264",
        "-c:a", "aac",
        "-shortest",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ERROR: ffmpeg failed rendering {output_path.name}:", file=sys.stderr)
        print(result.stderr, file=sys.stderr)
        sys.exit(1)

def concat_step_clips(step_paths: List[Path], output_path: Path) -> None:
    filelist_path = output_path.parent / "_concat_filelist.txt"
    with open(filelist_path, "w", encoding="utf-8") as f:
        for p in step_paths:
            f.write(f"file '{p.resolve()}'\n")

    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(filelist_path),
        "-c", "copy",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("ERROR: ffmpeg failed concatenating final video:", file=sys.stderr)
        print(result.stderr, file=sys.stderr)
        sys.exit(1)

    filelist_path.unlink(missing_ok=True)

def main() -> None:
    parser = argparse.ArgumentParser(description="Render the final edited + voiced video for a session.")
    parser.add_argument("session_folder", type=str)
    parser.add_argument(
        "--max-speedup", type=float, default=1.5,
        help="Maximum video speedup factor when video is longer than voiceover (default: 1.5)",
    )
    args = parser.parse_args()

    session_folder = Path(args.session_folder)
    outline_path = session_folder / "outline.json"
    decisions_path = session_folder / "edit_decisions.json"
    manifest_path = session_folder / "voiceover_manifest.json"
    video_path = session_folder / "recording.webm"
    render_tmp_dir = session_folder / "render_tmp"
    final_path = session_folder / "final_video.mp4"

    for path in (outline_path, decisions_path, manifest_path, video_path):
        if not path.is_file():
            print(f"ERROR: {path.name} not found in {session_folder}", file=sys.stderr)
            sys.exit(1)

    outline = json.loads(outline_path.read_text(encoding="utf-8"))
    edit_decisions = json.loads(decisions_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    keep_spans = get_keep_spans(edit_decisions)
    steps_by_index = {s_i: s for s_i, s in enumerate(outline.get("steps", []))}

    render_tmp_dir.mkdir(exist_ok=True)
    step_output_paths = []

    for entry in sorted(manifest, key=lambda m: m["step_index"]):
        step_index = entry["step_index"]
        step = steps_by_index.get(step_index)
        if step is None:
            print(f"WARNING: no outline step found for step_index {step_index}, skipping.", file=sys.stderr)
            continue

        subspans = get_step_keep_subspans(step["start_ms"], step["end_ms"], keep_spans)
        if not subspans:
            print(f"WARNING: step {step_index} has no kept video (fully cut?), skipping.", file=sys.stderr)
            continue

        video_duration_ms = sum(end - start for start, end in subspans)
        audio_duration_ms = entry["actual_duration_ms"]
        audio_path = session_folder / entry["audio_path"]
        output_path = render_tmp_dir / f"step_{step_index}.mp4"

        print(
            f"Rendering step {step_index} ('{entry['title']}'): "
            f"video={video_duration_ms}ms, audio={audio_duration_ms}ms..."
        )
        render_step(video_path, audio_path, subspans, video_duration_ms, audio_duration_ms, args.max_speedup, output_path)
        step_output_paths.append(output_path)

    if not step_output_paths:
        print("ERROR: no steps rendered -- nothing to concatenate.", file=sys.stderr)
        sys.exit(1)

    print(f"Concatenating {len(step_output_paths)} step clip(s) into final video...")
    concat_step_clips(step_output_paths, final_path)

    print(f"\nDone. Final video: {final_path}")
    print(f"(Per-step clips kept in {render_tmp_dir}/ for debugging -- safe to delete manually.)")


if __name__ == "__main__":
    main()