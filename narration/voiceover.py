"""
voiceover.py

Generates voiceover audio for each step in voiceover_script.json using
Kokoro TTS (local, no API key needed -- replaces ElevenLabs).

Usage:
    python voiceover.py <session_folder> [--voice VOICE] [--speed SPEED] [--lang-code CODE]

Reads:  voiceover_script.json
Writes: audio files to voiceover_audio/step_<index>.mp3
Writes: voiceover_manifest.json (same schema Phase 6/7 already expect --
        step_index, title, script_text, target_duration_hint_ms,
        actual_duration_ms, audio_path)
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import soundfile as sf
from pydub import AudioSegment

DEFAULT_VOICE = "af_heart"      # try af_bella, af_nicole, am_adam, am_michael, bf_emma, etc.
DEFAULT_SPEED = 1.0
DEFAULT_LANG_CODE = "a"         # 'a' = American English, 'b' = British English
KOKORO_SAMPLE_RATE = 24000      # Kokoro's native output sample rate

_pipeline = None  # lazily initialized -- loading the model is expensive; only pay for it if we actually run


def get_pipeline(lang_code: str):
    global _pipeline
    if _pipeline is None:
        from kokoro import KPipeline
        print(f"Loading Kokoro pipeline (lang_code='{lang_code}')...")
        _pipeline = KPipeline(lang_code=lang_code)
    return _pipeline


def generate_audio_for_text(pipeline, text: str, voice: str, speed: float) -> np.ndarray:
    """Runs Kokoro on a single script_text string, returns concatenated float32 PCM audio."""
    generator = pipeline(text, voice=voice, speed=speed)
    chunks = [audio for _, _, audio in generator]
    if not chunks:
        raise RuntimeError(f"No audio generated for text: {text!r}")
    return np.concatenate(chunks)


def save_as_mp3(audio_array: np.ndarray, sample_rate: int, output_path: Path) -> int:
    """Writes a numpy audio array to disk as mp3 (via a temp wav), returns duration in ms."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_wav = output_path.with_name(output_path.stem + "_temp.wav")
    sf.write(str(temp_wav), audio_array, sample_rate)
    try:
        audio_segment = AudioSegment.from_wav(str(temp_wav))
        audio_segment.export(str(output_path), format="mp3", bitrate="192k")
    finally:
        temp_wav.unlink(missing_ok=True)
    return len(audio_segment)  # duration in ms


def generate_step_audio(pipeline, voice: str, speed: float, script_text: str, output_path: Path) -> int:
    """Generate + save one step's voiceover, returns actual duration in ms."""
    audio_array = generate_audio_for_text(pipeline, script_text, voice, speed)
    return save_as_mp3(audio_array, KOKORO_SAMPLE_RATE, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate local voiceover audio for a session's script (Kokoro TTS).")
    parser.add_argument("session_folder", type=str)
    parser.add_argument(
        "--voice", type=str, default=DEFAULT_VOICE,
        help=f"Kokoro voice (default: {DEFAULT_VOICE}; try af_bella, af_nicole, am_adam, am_michael, bf_emma, etc.)",
    )
    parser.add_argument(
        "--speed", type=float, default=DEFAULT_SPEED,
        help=f"Speech speed multiplier -- adjust to better match target_duration_hint_ms (default: {DEFAULT_SPEED})",
    )
    parser.add_argument(
        "--lang-code", type=str, default=DEFAULT_LANG_CODE,
        help=f"Kokoro language code (default: '{DEFAULT_LANG_CODE}' = American English; 'b' = British English)",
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
    audio_dir.mkdir(exist_ok=True)

    pipeline = get_pipeline(args.lang_code)
    manifest: List[dict] = []

    for step in steps:
        step_index = step["step_index"]
        output_path = audio_dir / f"step_{step_index}.mp3"

        print(f"Generating audio for step {step_index} ('{step['title']}')...")
        try:
            actual_duration_ms = generate_step_audio(
                pipeline, args.voice, args.speed, step["script_text"], output_path
            )
        except Exception as err:
            print(f"  ERROR generating audio for step {step_index}: {err}", file=sys.stderr)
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
        print(
            f"  -> {actual_duration_ms}ms generated (target was "
            f"{step['target_duration_hint_ms']}ms, drift {drift_ms:+}ms)"
        )

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"\nDone. Generated {len(manifest)}/{len(steps)} step(s). Manifest written to {manifest_path}")
    if len(manifest) < len(steps):
        print("WARNING: some steps failed to generate -- check errors above before proceeding to Phase 6.", file=sys.stderr)


if __name__ == "__main__":
    main()