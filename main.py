"""Unified entry point for the Demo Recorder / AI Video Pipeline.

The Chrome extension (Phase 0) creates a session folder containing
``recording.webm`` and ``event-log.json``.  This program runs the Python
phases in the order defined by ``roadmap.md`` while keeping each phase's
outputs in that same folder.

Examples:
    python main.py status sessions/session-123
    python main.py run sessions/session-123
    python main.py phase 3 sessions/session-123
    python main.py serve sessions/session-123 --port 8000

``run`` validates Phase 0, then runs Phases 1 through 7. Use ``serve`` as the final,
long-running Phase 8 command; it exposes the player at ``/`` and the chat API.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ROOT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Phase:
    number: int
    name: str
    script: Path | None
    required_inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    description: str


PHASES = {
    0: Phase(
        0,
        "record",
        None,
        (),
        ("recording.webm", "event-log.json"),
        "Chrome extension capture (performed outside Python).",
    ),
    1: Phase(1, "transcribe", ROOT_DIR / "pipeline" / "transcribe.py", ("recording.webm",), ("transcript.json",), "Extract audio and create a timestamped transcript."),
    2: Phase(2, "outline", ROOT_DIR / "pipeline" / "outline.py", ("transcript.json", "event-log.json"), ("outline.json",), "Infer the objective and timestamped demo steps."),
    3: Phase(3, "edit", ROOT_DIR / "edits" / "edit.py", ("recording.webm", "transcript.json", "outline.json"), ("edit_decisions.json",), "Generate silence and semantic edit decisions."),
    4: Phase(4, "script", ROOT_DIR / "narration" / "script.py", ("transcript.json", "outline.json", "edit_decisions.json"), ("voiceover_script.json",), "Rewrite the kept narration for voiceover."),
    5: Phase(5, "voiceover", ROOT_DIR / "narration" / "voiceover.py", ("voiceover_script.json",), ("voiceover_manifest.json",), "Generate and measure voiceover clips."),
    6: Phase(6, "render", ROOT_DIR / "edits" / "render.py", ("recording.webm", "outline.json", "edit_decisions.json", "voiceover_manifest.json"), ("final_video.mp4",), "Render the edited, retimed video."),
    7: Phase(7, "knowledge", ROOT_DIR / "chat" / "knowledge.py", ("outline.json", "voiceover_manifest.json", "final_video.mp4"), ("kb_index.json",), "Build the final-video timestamp knowledge base."),
    8: Phase(8, "chat", ROOT_DIR / "chat" / "bot.py", ("kb_index.json",), (), "Start the FastAPI question-answering server."),
}

PREVIEW_SCRIPT = ROOT_DIR / "edits" / "preview.py"


def normalize_environment() -> dict[str, str]:
    """Support the variable names accepted inconsistently by older phases."""
    env = os.environ.copy()
    gemini_key = env.get("GEMINI_API_KEY") or env.get("GEMINI_KEY")
    if gemini_key:
        env.setdefault("GEMINI_API_KEY", gemini_key)
        env.setdefault("GEMINI_KEY", gemini_key)

    # narration/voiceover.py currently reads 11Labs, while its documentation
    # advertises ELEVENLABS_API_KEY.  Keep the documented name usable here.
    if env.get("ELEVENLABS_API_KEY"):
        env.setdefault("11Labs", env["ELEVENLABS_API_KEY"])
    return env


def session_path(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"session folder not found: {path}")
    return path


def missing_files(session: Path, names: Iterable[str]) -> list[str]:
    return [name for name in names if not (session / name).is_file()]


def ensure_ready(phase: Phase, session: Path) -> None:
    missing = missing_files(session, phase.required_inputs)
    if missing:
        formatted = ", ".join(missing)
        raise RuntimeError(
            f"Phase {phase.number} ({phase.name}) cannot run; missing: {formatted}. "
            "Run the preceding roadmap phase first."
        )


def run_phase(phase_number: int, session: Path, args: argparse.Namespace) -> None:
    phase = PHASES[phase_number]
    if phase_number == 0:
        missing = missing_files(session, phase.outputs)
        if missing:
            raise RuntimeError(
                "Phase 0 is performed by the Chrome extension. Its session folder is missing: "
                + ", ".join(missing)
            )
        print("Phase 0 is complete: recorder inputs found.")
        return

    ensure_ready(phase, session)
    command = [sys.executable, str(phase.script), str(session)]

    if phase_number in (2, 3, 4) and args.model:
        command.extend(["--model", args.model])
    if phase_number == 1 and args.whisper_model:
        command.extend(["--model", args.whisper_model])
    if phase_number == 3:
        command.extend(["--min-silence-ms", str(args.min_silence_ms), "--keep-padding-ms", str(args.keep_padding_ms)])
    if phase_number == 5:
        if args.tts_model:
            command.extend(["--model", args.tts_model])
        if args.voice:
            command.extend(["--voice", args.voice])
    if phase_number == 6:
        command.extend(["--max-speedup", str(args.max_speedup)])
    if phase_number == 8:
        command.extend(["--port", str(args.port)])

    print(f"\n=== Phase {phase.number}: {phase.name} ===\n{phase.description}")
    subprocess.run(command, cwd=ROOT_DIR, env=normalize_environment(), check=True)

    if phase.outputs:
        missing = missing_files(session, phase.outputs)
        if missing:
            raise RuntimeError(
                f"Phase {phase.number} completed without its expected output(s): "
                + ", ".join(missing)
            )


def print_status(session: Path) -> None:
    print(f"Session: {session}\n")
    for number, phase in PHASES.items():
        if number == 8:
            state = "ready" if not missing_files(session, phase.required_inputs) else "waiting"
        else:
            expected = phase.outputs
            state = "complete" if expected and not missing_files(session, expected) else "waiting"
        detail = ", ".join(phase.outputs or phase.required_inputs) or "extension action"
        print(f"{state:8} Phase {number}: {phase.name:<11} ({detail})")
    print("\nPlayer UI: available at http://localhost:<port>/ after `serve` starts.")


def render_cut_preview(session: Path) -> None:
    """Run the Phase 3 visual-validation helper without changing its source."""
    required = ("recording.webm", "edit_decisions.json")
    missing = missing_files(session, required)
    if missing:
        raise RuntimeError("Cut preview cannot run; missing: " + ", ".join(missing))
    print("\n=== Phase 3 validation: preview ===\nRendering the naive cut preview...")
    subprocess.run(
        [sys.executable, str(PREVIEW_SCRIPT), str(session)],
        cwd=ROOT_DIR,
        env=normalize_environment(),
        check=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the demo-video pipeline in roadmap order.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_session_command(name: str, help_text: str) -> argparse.ArgumentParser:
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("session_folder", type=session_path)
        return command

    add_session_command("status", "Show which roadmap outputs exist.")
    run = add_session_command("run", "Validate Phase 0, then run Phases 1 through 7.")
    add_session_command("preview", "Render the Phase 3 naive-cut validation preview.")
    phase = subparsers.add_parser("phase", help="Run exactly one phase (0-7).")
    phase.add_argument("number", type=int, choices=range(0, 8))
    phase.add_argument("session_folder", type=session_path)
    serve = add_session_command("serve", "Start the Phase 8 player and chat API.")

    for command in (run, phase, serve):
        command.add_argument("--model", help="Gemini model for Phases 2-4.")
        command.add_argument("--whisper-model", default="medium", help="faster-whisper model for Phase 1.")
        command.add_argument("--tts-model", help="ElevenLabs model for Phase 5.")
        command.add_argument("--voice", help="ElevenLabs voice ID for Phase 5.")
        command.add_argument("--min-silence-ms", type=int, default=700, help="Phase 3 silence threshold.")
        command.add_argument("--keep-padding-ms", type=int, default=200, help="Phase 3 silence padding.")
        command.add_argument("--max-speedup", type=float, default=1.5, help="Phase 6 maximum video speed-up.")
        command.add_argument("--port", type=int, default=8000, help="Player and chat API port.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        if args.command == "status":
            print_status(args.session_folder)
        elif args.command == "run":
            for number in range(0, 8):
                run_phase(number, args.session_folder, args)
            print("\nPipeline complete. Start the player with: python main.py serve <session_folder>")
        elif args.command == "preview":
            render_cut_preview(args.session_folder)
        elif args.command == "phase":
            run_phase(args.number, args.session_folder, args)
        elif args.command == "serve":
            run_phase(8, args.session_folder, args)
    except RuntimeError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        raise SystemExit(1) from err
    except subprocess.CalledProcessError as err:
        print(f"ERROR: Phase command failed with exit code {err.returncode}.", file=sys.stderr)
        raise SystemExit(err.returncode) from err


if __name__ == "__main__":
    main()
