"""
voiceover.py

Phase 5 of the pipeline (see ROADMAP.md): generates synthesized voiceover
audio for each step's script, and records the ACTUAL generated duration per
clip (critical input for Phase 6's retiming problem -- we already saw a
real case in Phase 4 where target_duration_hint_ms and the eventual spoken
length diverge significantly).

Usage:
    export GEMINI_API_KEY=your_key_here
    python voiceover.py <session_folder> [--voice VOICE_NAME] [--model MODEL_NAME]

Input:
    <session_folder>/voiceover_script.json   (Phase 4)

Output:
    <session_folder>/voiceover_audio/step_<index>.wav   (one file per step)
    <session_folder>/voiceover_manifest.json
    Shape: [
      { "step_index": int, "title": str, "script_text": str,
        "target_duration_hint_ms": int, "actual_duration_ms": int,
        "audio_path": str },
      ...
    ]

WHY GEMINI TTS (not ElevenLabs/OpenAI): decided based on a quality/cost/
convenience comparison at the time of building this phase -- Gemini TTS
reuses the exact same API key and google-genai package already used for
Phases 2-4, at meaningfully lower cost, with quality close enough for this
use case. No voice cloning support, which isn't a requirement here. See
ROADMAP.md Phase 5 for the recorded decision -- revisit if voiceover
quality turns out to be a real complaint once you hear it against your
actual demos.

MODEL/VOICE NAMES: TTS model IDs and voice names on Gemini's side have
shifted over time (this script uses "gemini-3.1-flash-tts-preview" and
voice "Kore" as of when this was written). If this 404s or errors when you
run it, check https://ai.google.dev/gemini-api/docs/speech-generation for
the current model ID and voice list, and pass --model/--voice accordingly
-- don't assume the default is still correct months from now.

Requires:
    pip install -r requirements.txt   (google-genai)
"""

import argparse
import json
import os
import sys
import wave
from pathlib import Path
from typing import List

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def get_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY or GEMINI_KEY is not set")

    if not os.getenv("GEMINI_API_KEY") and os.getenv("GEMINI_KEY"):
        os.environ["GEMINI_API_KEY"] = api_key

    return api_key


def save_wave_file(filename: Path, pcm_data: bytes, channels: int = 1, rate: int = 24000, sample_width: int = 2) -> None:
    """
    Gemini TTS returns raw PCM audio (per official examples) -- this wraps
    it in a proper WAV container so any downstream tool (ffmpeg in Phase 6,
    a media player for manual review) can read it directly.
    """
    with wave.open(str(filename), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(rate)
        wf.writeframes(pcm_data)


def get_wav_duration_ms(filename: Path) -> int:
    with wave.open(str(filename), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return round((frames / rate) * 1000)


def generate_step_audio(client, model_name: str, voice_name: str, script_text: str, output_path: Path) -> None:
    from google.genai import types

    # Wrapping with a style instruction, since Gemini TTS supports
    # natural-language delivery direction (tone/pace) rather than requiring
    # SSML. Kept generic and consistent across all steps deliberately --
    # per-step tone variation isn't something this pipeline decides yet.
    contents = f"In a clear, friendly, professional tone, say: {script_text}"

    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
                )
            ),
        ),
    )

    pcm_data = response.candidates[0].content.parts[0].inline_data.data
    save_wave_file(output_path, pcm_data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate voiceover audio for a session's script.")
    parser.add_argument("session_folder", type=str)
    parser.add_argument(
        "--model", type=str, default="gemini-3.1-flash-tts-preview",
        help="Gemini TTS model (default: gemini-3.1-flash-tts-preview -- verify this is still current)",
    )
    parser.add_argument(
        "--voice", type=str, default="Kore",
        help="Gemini prebuilt voice name (default: Kore)",
    )
    args = parser.parse_args()

    session_folder = Path(args.session_folder)
    script_path = session_folder / "voiceover_script.json"
    audio_dir = session_folder / "voiceover_audio"
    manifest_path = session_folder / "voiceover_manifest.json"

    if not script_path.is_file():
        print(f"ERROR: voiceover_script.json not found in {session_folder}", file=sys.stderr)
        sys.exit(1)

    try:
        from google import genai
    except ImportError:
        print("ERROR: google-genai not installed. Run: pip install -r requirements.txt", file=sys.stderr)
        sys.exit(1)

    steps = json.loads(script_path.read_text(encoding="utf-8"))
    audio_dir.mkdir(exist_ok=True)

    api_key = get_api_key()
    client = genai.Client(api_key=api_key)
    manifest: List[dict] = []

    for step in steps:
        step_index = step["step_index"]
        output_path = audio_dir / f"step_{step_index}.wav"

        print(f"Generating audio for step {step_index} ('{step['title']}')...")
        try:
            generate_step_audio(client, args.model, args.voice, step["script_text"], output_path)
        except Exception as err:
            print(f"  ERROR generating audio for step {step_index}: {err}", file=sys.stderr)
            continue

        actual_duration_ms = get_wav_duration_ms(output_path)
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

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"\nDone. Generated {len(manifest)}/{len(steps)} step(s). Manifest written to {manifest_path}")
    if len(manifest) < len(steps):
        print("WARNING: some steps failed to generate -- check errors above before proceeding to Phase 6.", file=sys.stderr)


if __name__ == "__main__":
    main()