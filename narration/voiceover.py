"""
voiceover.py

Usage:
    export ELEVENLABS_API_KEY=your_key_here
    python voiceover.py <session_folder> [--voice VOICE_ID] [--model MODEL_NAME]
"""

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import List

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def get_api_key() -> str:
    api_key = os.getenv("11Labs") or os.getenv("ELEVENLABS_API_KEY")
    if not api_key:
        raise RuntimeError("ELEVENLABS_API_KEY is not set")

    return api_key


def get_audio_duration_ms(filename: Path) -> int:
    """Return an encoded audio file's duration using ffprobe (bundled with ffmpeg)."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(filename),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe could not read {filename.name}: {result.stderr.strip()}")
    try:
        return round(float(result.stdout.strip()) * 1000)
    except ValueError as err:
        raise RuntimeError(f"ffprobe returned no duration for {filename.name}") from err


def generate_step_audio(api_key: str, model_name: str, voice_id: str, script_text: str, output_path: Path) -> None:
    """Create an MP3 with ElevenLabs' Create speech endpoint."""
    request_body = json.dumps({"text": script_text, "model_id": model_name}).encode("utf-8")
    request = urllib.request.Request(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=mp3_44100_128",
        data=request_body,
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            audio_data = response.read()
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ElevenLabs returned HTTP {err.code}: {detail}") from err
    except urllib.error.URLError as err:
        raise RuntimeError(f"Could not reach ElevenLabs: {err.reason}") from err

    if not audio_data:
        raise RuntimeError("ElevenLabs returned an empty audio response")
    output_path.write_bytes(audio_data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate voiceover audio for a session's script.")
    parser.add_argument("session_folder", type=str)
    parser.add_argument(
        "--model", type=str, default="eleven_multilingual_v2",
        help="ElevenLabs TTS model (default: eleven_multilingual_v2)",
    )
    parser.add_argument(
        "--voice", type=str, default="JBFqnCBsd6RMkjVDRZzb",
        help="ElevenLabs voice ID (default: JBFqnCBsd6RMkjVDRZzb)",
    )
    args = parser.parse_args()

    session_folder = Path(args.session_folder)
    script_path = session_folder / "voiceover_script.json"
    audio_dir = session_folder / "voiceover_audio"
    manifest_path = session_folder / "voiceover_manifest.json"

    if not script_path.is_file():
        print(f"ERROR: voiceover_script.json not found in {session_folder}", file=sys.stderr)
        sys.exit(1)

    steps = json.loads(script_path.read_text(encoding="utf-8"))
    if not isinstance(steps, list) or not steps:
        print("ERROR: voiceover_script.json must contain at least one step.", file=sys.stderr)
        sys.exit(1)
    seen_step_indices = set()
    for position, step in enumerate(steps):
        step_index = step.get("step_index") if isinstance(step, dict) else None
        script_text = step.get("script_text") if isinstance(step, dict) else None
        if not isinstance(step_index, int) or isinstance(step_index, bool):
            print(f"ERROR: voiceover script entry {position} has an invalid step_index.", file=sys.stderr)
            sys.exit(1)
        if step_index in seen_step_indices:
            print(f"ERROR: voiceover_script.json has duplicate step_index {step_index}.", file=sys.stderr)
            sys.exit(1)
        if not isinstance(script_text, str) or not script_text.strip():
            print(f"ERROR: voiceover script entry {position} has no script_text.", file=sys.stderr)
            sys.exit(1)
        seen_step_indices.add(step_index)
    audio_dir.mkdir(exist_ok=True)

    api_key = get_api_key()
    manifest: List[dict] = []
    failures: List[int] = []

    for step in steps:
        step_index = step["step_index"]
        output_path = audio_dir / f"step_{step_index}.mp3"

        print(f"Generating audio for step {step_index} ('{step['title']}')...")
        try:
            generate_step_audio(api_key, args.model, args.voice, step["script_text"], output_path)
        except Exception as err:
            print(f"  ERROR generating audio for step {step_index}: {err}", file=sys.stderr)
            failures.append(step_index)
            continue

        try:
            actual_duration_ms = get_audio_duration_ms(output_path)
        except RuntimeError as err:
            print(f"  ERROR reading audio for step {step_index}: {err}", file=sys.stderr)
            failures.append(step_index)
            continue
        manifest.append({
            "step_index": step_index,
            "title": step["title"],
            "script_text": step["script_text"],
            "target_duration_hint_ms": step["target_duration_hint_ms"],
            "actual_duration_ms": actual_duration_ms,
            "audio_path": str(output_path.relative_to(session_folder)),
        })

        drift_ms = actual_duration_ms - step["target_duration_hint_ms"]
        print(f"  -> {actual_duration_ms}ms generated (original kept audio was {step['target_duration_hint_ms']}ms, drift {drift_ms:+}ms)")

    if failures:
        print(
            "ERROR: voiceover generation failed for step(s): "
            + ", ".join(map(str, failures))
            + ". No manifest was written, so Phase 6 cannot use a partial result.",
            file=sys.stderr,
        )
        sys.exit(1)

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"\nDone. Generated {len(manifest)}/{len(steps)} step(s). Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
