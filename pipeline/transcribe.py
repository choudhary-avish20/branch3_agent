"""
transcribe.py
    python transcribe.py sessions/session-1785387308536-38wueb
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def check_ffmpeg_available() -> None:
    if shutil.which("ffmpeg") is None:
        print(
            "ERROR: ffmpeg not found on PATH. Install it first:\n"
            "  macOS:   brew install ffmpeg\n"
            "  Ubuntu:  sudo apt install ffmpeg\n"
            "  Windows: https://ffmpeg.org/download.html",
            file=sys.stderr,
        )
        sys.exit(1)


def extract_audio(video_path: Path, audio_path: Path) -> None:
    """
    Extracts mono 16kHz WAV audio from the recording -- the format Whisper
    models expect. Overwrites any existing file at audio_path.
    """
    cmd = [
        "ffmpeg",
        "-y",  # overwrite without prompting
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-f", "wav",
        str(audio_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("ERROR: ffmpeg failed to extract audio:", file=sys.stderr)
        print(result.stderr, file=sys.stderr)
        sys.exit(1)


def transcribe_audio(audio_path: Path, model_size: str) -> list[dict]:
    """
    Runs faster-whisper on the extracted audio and returns a list of
    { text, start_ms, end_ms } segments.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print(
            "ERROR: faster-whisper not installed. Run:\n"
            "  pip install -r requirements.txt",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Loading Whisper model '{model_size}' (first run will download it)...")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    print("Transcribing... (this can take a while on CPU, especially for longer recordings)")
    segments, info = model.transcribe(str(audio_path), beam_size=5)

    print(f"Detected language: {info.language} (confidence {info.language_probability:.2f})")

    transcript = []
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue  # skip empty segments (can happen on near-silent audio)
        transcript.append({
            "text": text,
            "start_ms": round(segment.start * 1000),
            "end_ms": round(segment.end * 1000),
        })

    return transcript


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe a recorded demo session.")
    parser.add_argument(
        "session_folder",
        type=str,
        help="Path to the session folder containing recording.webm",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="medium",
        help="Whisper model size: tiny, base, small, medium, large-v3 (default: medium)",
    )
    args = parser.parse_args()

    session_folder = Path(args.session_folder)
    video_path = session_folder / "recording.webm"
    audio_path = session_folder / "_audio_extracted.wav"
    transcript_path = session_folder / "transcript.json"

    if not session_folder.is_dir():
        print(f"ERROR: session folder not found: {session_folder}", file=sys.stderr)
        sys.exit(1)
    if not video_path.is_file():
        print(f"ERROR: recording.webm not found in {session_folder}", file=sys.stderr)
        sys.exit(1)

    check_ffmpeg_available()

    print(f"Extracting audio from {video_path}...")
    extract_audio(video_path, audio_path)

    transcript = transcribe_audio(audio_path, args.model)

    if not transcript:
        print(
            "WARNING: transcript is empty -- either the recording had no "
            "speech, audio wasn't captured (e.g. mic denied and no system "
            "audio), or the model couldn't detect any segments. "
            "transcript.json will be an empty array.",
            file=sys.stderr,
        )

    with open(transcript_path, "w", encoding="utf-8") as f:
        json.dump(transcript, f, indent=2, ensure_ascii=False)

    audio_path.unlink(missing_ok=True)

    print(f"Done. Wrote {len(transcript)} segments to {transcript_path}")


if __name__ == "__main__":
    main()