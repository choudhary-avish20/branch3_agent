"""
knowledge_base.py

Usage:
    python knowledge_base.py <session_folder>
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Optional


def get_video_duration_ms(video_path: Path) -> Optional[int]:
    if not video_path.is_file():
        return None
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return None
    return round(float(result.stdout.strip()) * 1000)


def validate_manifest(manifest: object, outline: object) -> list[dict]:
    """Ensure the index represents exactly the rendered outline steps."""
    if not isinstance(manifest, list):
        raise ValueError("voiceover_manifest.json must contain a JSON list.")
    if not isinstance(outline, dict) or not isinstance(outline.get("steps"), list):
        raise ValueError("outline.json must contain a steps list.")

    expected_indices = set(range(len(outline["steps"])))
    seen_indices = set()
    for position, entry in enumerate(manifest):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry {position} must be an object.")
        step_index = entry.get("step_index")
        duration = entry.get("actual_duration_ms")
        script_text = entry.get("script_text")
        if not isinstance(step_index, int) or isinstance(step_index, bool):
            raise ValueError(f"Manifest entry {position} has an invalid step_index.")
        if step_index in seen_indices:
            raise ValueError(f"Manifest contains duplicate step_index {step_index}.")
        if not isinstance(duration, int) or isinstance(duration, bool) or duration <= 0:
            raise ValueError(f"Manifest entry {position} has an invalid actual_duration_ms.")
        if not isinstance(script_text, str) or not script_text.strip():
            raise ValueError(f"Manifest entry {position} has no script_text.")
        seen_indices.add(step_index)

    if seen_indices != expected_indices:
        raise ValueError("Voiceover manifest step indices do not match outline.json.")
    return manifest


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python knowledge_base.py <session_folder>", file=sys.stderr)
        sys.exit(1)

    session_folder = Path(sys.argv[1])
    manifest_path = session_folder / "voiceover_manifest.json"
    outline_path = session_folder / "outline.json"
    final_video_path = session_folder / "final_video.mp4"
    kb_path = session_folder / "kb_index.json"

    if not manifest_path.is_file():
        print(f"ERROR: voiceover_manifest.json not found in {session_folder}", file=sys.stderr)
        sys.exit(1)
    if not outline_path.is_file():
        print(f"ERROR: outline.json not found in {session_folder}", file=sys.stderr)
        sys.exit(1)
    if not final_video_path.is_file():
        print(f"ERROR: final_video.mp4 not found in {session_folder}", file=sys.stderr)
        sys.exit(1)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    outline = json.loads(outline_path.read_text(encoding="utf-8"))
    try:
        manifest = validate_manifest(manifest, outline)
    except ValueError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)
    outline_steps_by_index = {i: s for i, s in enumerate(outline.get("steps", []))}

    kb_entries = []
    cumulative_ms = 0

    for entry in sorted(manifest, key=lambda m: m["step_index"]):
        step_index = entry["step_index"]
        final_start_ms = cumulative_ms
        final_end_ms = cumulative_ms + entry["actual_duration_ms"]
        cumulative_ms = final_end_ms

        original_step = outline_steps_by_index.get(step_index, {})

        kb_entries.append({
            "step_index": step_index,
            "title": entry["title"],
            # "content" is what the viewer actually HEARS in the final video
            # (the voiceover script), not the original raw narration or the
            # outline's summary -- that's what a question-answering agent
            # should be grounded in, since it's what the user will have just
            # watched/heard.
            "content": entry["script_text"],
            "original_description": original_step.get("description", ""),
            "final_start_ms": final_start_ms,
            "final_end_ms": final_end_ms,
        })

    with open(kb_path, "w", encoding="utf-8") as f:
        json.dump(kb_entries, f, indent=2, ensure_ascii=False)

    print(f"Done. Wrote {len(kb_entries)} chunk(s) to {kb_path}")
    print(f"Computed total duration: {cumulative_ms}ms")

    actual_duration_ms = get_video_duration_ms(final_video_path)
    if actual_duration_ms is not None:
        drift_ms = actual_duration_ms - cumulative_ms
        print(f"final_video.mp4 actual duration: {actual_duration_ms}ms (drift {drift_ms:+}ms)")
        if abs(drift_ms) > 200:
            print(
                "WARNING: drift is larger than expected -- this could indicate "
                "a bug in Phase 6's retiming, not necessarily this script.",
                file=sys.stderr,
            )
    else:
        print("(final_video.mp4 not found or unreadable -- skipping duration cross-check.)")


if __name__ == "__main__":
    main()
