"""Single-file backend for the recorded-demo video pipeline.

The Chrome extension is intentionally outside this program.  It creates a
session folder containing ``recording.webm`` and ``event-log.json``; this file
performs every subsequent stage and can serve the finished video/chat UI.

Examples:
    python main.py run sessions/session-123
    python main.py phase 3 sessions/session-123 --provider ollama
    python main.py serve sessions/session-123
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")


# --- Structured LLM calls ----------------------------------------------------

DEFAULT_MODELS = {"gemini": "gemini-2.5-flash", "ollama": "qwen2.5:1.5b"}

_gemini_client = None
_gemini_client_key: Optional[str] = None


def _get_gemini_client(key: Optional[str] = None):
    global _gemini_client, _gemini_client_key
    resolved_key = key or os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_KEY")
    if _gemini_client is None or _gemini_client_key != resolved_key:
        from google import genai
        _gemini_client = genai.Client(api_key=resolved_key) if resolved_key else genai.Client()
        _gemini_client_key = resolved_key
    return _gemini_client


def generate_structured(prompt: str, schema: type[BaseModel], provider: str, model: Optional[str]) -> dict:
    """Call Gemini or local Ollama and return schema-constrained JSON."""
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"Unsupported LLM provider: {provider}")
    resolved = model or DEFAULT_MODELS[provider]
    if provider == "gemini":
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is required when --provider gemini is used.")
        client = _get_gemini_client(key)
        try:
            response = client.models.generate_content(
                model=resolved, contents=prompt,
                config={"response_mime_type": "application/json", "response_schema": schema},
            )
        except RuntimeError as err:
            if "client has been closed" not in str(err):
                raise
            global _gemini_client, _gemini_client_key
            _gemini_client = None
            _gemini_client_key = None
            client = _get_gemini_client(key)
            response = client.models.generate_content(
                model=resolved, contents=prompt,
                config={"response_mime_type": "application/json", "response_schema": schema},
            )
        text = response.text
        if text is None:
            raise RuntimeError("Gemini returned no text in the response.")
        return json.loads(text)
    import ollama
    try:
        response = ollama.chat(model=resolved, messages=[{"role": "user", "content": prompt}], format=schema.model_json_schema())
    except ConnectionError as err:
        raise RuntimeError("Could not reach Ollama. Start it with `ollama serve`.") from err
    return json.loads(response["message"]["content"])


# --- Common media/filesystem helpers ----------------------------------------

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))

def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def require(session: Path, *names: str) -> None:
    missing = [name for name in names if not (session / name).is_file()]
    if missing:
        raise RuntimeError(f"Missing required session file(s): {', '.join(missing)}")

def command(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, check=False)

def check_media_tools() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise RuntimeError("Required media tool(s) not on PATH: " + ", ".join(missing))

def media_duration_ms(path: Path) -> int:
    result = command(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)])
    try:
        return round(float(result.stdout.strip()) * 1000)
    except ValueError as err:
        raise RuntimeError(f"ffprobe could not determine duration for {path.name}: {result.stderr.strip()}") from err

def extract_audio(video: Path, wav: Path) -> None:
    result = command(["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(wav)])
    if result.returncode:
        raise RuntimeError(f"ffmpeg audio extraction failed:\n{result.stderr}")

def spans_overlap(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < span_end and end > span_start for span_start, span_end in spans)


def validate_voiceover_manifest(
    session: Path, manifest: Any, step_count: int, *, require_audio_files: bool = True
) -> list[dict]:
    """Reject incomplete, malformed, or path-escaping render inputs early."""
    if not isinstance(manifest, list) or not manifest:
        raise RuntimeError("voiceover_manifest.json must contain at least one entry.")

    expected, seen = set(range(step_count)), set()
    session_root = session.resolve()
    for position, entry in enumerate(manifest):
        if not isinstance(entry, dict):
            raise RuntimeError(f"Voiceover manifest entry {position} must be an object.")
        index = entry.get("step_index")
        duration = entry.get("actual_duration_ms")
        audio_path = entry.get("audio_path")
        if not isinstance(index, int) or isinstance(index, bool) or index in seen:
            raise RuntimeError(f"Voiceover manifest entry {position} has an invalid or duplicate step_index.")
        if not isinstance(duration, int) or isinstance(duration, bool) or duration <= 0:
            raise RuntimeError(f"Voiceover manifest entry {position} has an invalid actual_duration_ms.")
        if not isinstance(audio_path, str) or not audio_path:
            raise RuntimeError(f"Voiceover manifest entry {position} has an invalid audio_path.")
        resolved_audio = (session / audio_path).resolve()
        if session_root not in resolved_audio.parents:
            raise RuntimeError(f"Voiceover manifest entry {position} references an unsafe audio file.")
        if require_audio_files and not resolved_audio.is_file():
            raise RuntimeError(f"Voiceover manifest entry {position} references a missing audio file.")
        if not isinstance(entry.get("script_text"), str) or not entry["script_text"].strip():
            raise RuntimeError(f"Voiceover manifest entry {position} has no script_text.")
        seen.add(index)
    if seen != expected:
        raise RuntimeError("Voiceover manifest step indices do not exactly match outline steps.")
    return manifest


# --- Phase 1: transcription --------------------------------------------------

def phase_transcribe(session: Path, args: argparse.Namespace) -> None:
    require(session, "recording.webm"); check_media_tools()
    wav = session / "_audio_extracted.wav"
    try:
        print("Extracting audio and loading Whisper...")
        extract_audio(session / "recording.webm", wav)
        from faster_whisper import WhisperModel
        model = WhisperModel(args.whisper_model, device="cpu", compute_type="int8")
        segments, info = model.transcribe(str(wav), beam_size=5)
        transcript = [{"text": s.text.strip(), "start_ms": round(s.start * 1000), "end_ms": round(s.end * 1000)} for s in segments if s.text.strip()]
        write_json(session / "transcript.json", transcript)
        print(f"Wrote {len(transcript)} transcript segments (language: {info.language}).")
    finally:
        wav.unlink(missing_ok=True)


# --- Phase 2: outline --------------------------------------------------------

class OutlineStep(BaseModel):
    title: str
    description: str
    start_ms: int
    end_ms: int
    related_event_indices: list[int]

class Outline(BaseModel):
    objective: str
    steps: list[OutlineStep]

def event_description(index: int, event: dict) -> Optional[str]:
    payload, kind = event.get("payload", {}), event.get("type")
    element = payload.get("element") or {}
    label = element.get("ariaLabel") or element.get("text") or element.get("testId") or element.get("tag") or "element"
    t = event.get("timestamp", 0)
    if kind == "click": return f"[{index}] t={t}ms CLICK {label!r}"
    if kind == "input": return f"[{index}] t={t}ms INPUT {payload.get('value', '')!r} into {label!r}"
    if kind == "navigation": return f"[{index}] t={t}ms NAVIGATION {payload.get('title', '')!r} {payload.get('url', '')}"
    if kind == "focus": return f"[{index}] t={t}ms FOCUS {label!r}"
    return None

def phase_outline(session: Path, args: argparse.Namespace) -> None:
    require(session, "transcript.json", "event-log.json")
    transcript, events = read_json(session / "transcript.json"), read_json(session / "event-log.json")
    narration = "\n".join(f"[t={s['start_ms']}-{s['end_ms']}ms] {s['text']!r}" for s in transcript) or "(none)"
    actions = "\n".join(line for i, event in enumerate(events) if (line := event_description(i, event))) or "(none)"
    prompt = f"""Analyze this timestamped software-demo recording. Infer its overall objective and an ordered 3-8 step outline. Use both sources, cover the whole recording without unexplained gaps, and only cite event indices that belong to each step.

NARRATION:\n{narration}\n\nEVENT LOG:\n{actions}"""
    output = generate_structured(prompt, Outline, args.provider, args.model)
    write_json(session / "outline.json", output)
    print(f"Wrote outline with {len(output.get('steps', []))} steps.")


# --- Phase 3: edit decisions -------------------------------------------------

class SemanticCut(BaseModel):
    start_ms: int
    end_ms: int
    reason: str
class SemanticCuts(BaseModel):
    cuts: list[SemanticCut]

def silence_cuts(wav: Path, threshold: int, padding: int) -> list[dict]:
    from pydub import AudioSegment
    from pydub.silence import detect_silence
    audio = AudioSegment.from_wav(str(wav))
    ranges = detect_silence(audio, min_silence_len=threshold, silence_thresh=audio.dBFS - 16)
    return [{"start_ms": start + padding, "end_ms": end - padding, "reason": "dead_air"} for start, end in ranges if end - start - 2 * padding >= threshold // 2]

def merge_cuts(duration: int, candidates: list[dict]) -> list[dict]:
    normalized = []
    for cut in candidates:
        start, end = max(0, int(cut["start_ms"])), min(duration, int(cut["end_ms"]))
        if end > start: normalized.append({"start_ms": start, "end_ms": end, "reason": cut.get("reason", "cut")})
    merged: list[dict] = []
    for cut in sorted(normalized, key=lambda item: item["start_ms"]):
        if merged and cut["start_ms"] <= merged[-1]["end_ms"]:
            merged[-1]["end_ms"] = max(merged[-1]["end_ms"], cut["end_ms"])
        else: merged.append(cut)
    timeline, cursor = [], 0
    for cut in merged:
        if cut["start_ms"] > cursor: timeline.append({"start_ms": cursor, "end_ms": cut["start_ms"], "action": "keep", "reason": None})
        timeline.append({**cut, "action": "cut"}); cursor = cut["end_ms"]
    if cursor < duration: timeline.append({"start_ms": cursor, "end_ms": duration, "action": "keep", "reason": None})
    return timeline or [{"start_ms": 0, "end_ms": duration, "action": "keep", "reason": None}]

def phase_edit(session: Path, args: argparse.Namespace) -> None:
    require(session, "recording.webm", "transcript.json", "outline.json"); check_media_tools()
    video, wav = session / "recording.webm", session / "_audio_extracted.wav"
    try:
        extract_audio(video, wav)
        transcript, outline = read_json(session / "transcript.json"), read_json(session / "outline.json")
        text = "\n".join(f"{s['start_ms']}-{s['end_ms']}ms: {s['text']!r}" for s in transcript)
        prompt = f"""Find only clearly removable verbal restarts, false starts, or redundant explanations in this demo transcript. Return no cuts if none. Objective: {outline.get('objective', '')}\n\n{text}"""
        semantic = generate_structured(prompt, SemanticCuts, args.provider, args.model).get("cuts", [])
        candidates = silence_cuts(wav, args.min_silence_ms, args.keep_padding_ms) + [cut if isinstance(cut, dict) else cut.model_dump() for cut in semantic]
        decisions = merge_cuts(media_duration_ms(video), candidates)
        write_json(session / "edit_decisions.json", decisions)
        print(f"Wrote {len(decisions)} contiguous edit decisions.")
    finally:
        wav.unlink(missing_ok=True)


# --- Phase 4: voiceover script ----------------------------------------------

class RewrittenStep(BaseModel):
    step_index: int
    script_text: str
class RewrittenScript(BaseModel):
    steps: list[RewrittenStep]

def phase_script(session: Path, args: argparse.Namespace) -> None:
    require(session, "transcript.json", "outline.json", "edit_decisions.json")
    transcript, outline, decisions = (read_json(session / name) for name in ("transcript.json", "outline.json", "edit_decisions.json"))
    keep = [(d["start_ms"], d["end_ms"]) for d in decisions if d["action"] == "keep"]
    records = []
    for index, step in enumerate(outline.get("steps", [])):
        narration = " ".join(s["text"] for s in transcript if s["start_ms"] < step["end_ms"] and s["end_ms"] > step["start_ms"] and spans_overlap(s["start_ms"], s["end_ms"], keep)).strip()
        duration = sum(max(0, min(step["end_ms"], end) - max(step["start_ms"], start)) for start, end in keep)
        records.append({"step_index": index, "title": step["title"], "description": step["description"], "narration": narration, "target_duration_hint_ms": duration})
    blocks = "\n\n".join(f"STEP {r['step_index']}: {r['title']}\nDescription: {r['description']}\nOriginal narration: {r['narration'] or '(none)'}" for r in records)
    prompt = f"""Rewrite a concise, accurate, friendly voiceover for every step below. Preserve stated technical facts; do not invent details. Where narration is absent, describe only the provided step description.\n\n{blocks}"""
    rewritten = generate_structured(prompt, RewrittenScript, args.provider, args.model)
    by_index = {item["step_index"]: item["script_text"] for item in rewritten.get("steps", [])}
    output = [{"step_index": r["step_index"], "title": r["title"], "script_text": by_index.get(r["step_index"], r["narration"] or r["description"]), "target_duration_hint_ms": r["target_duration_hint_ms"], "had_original_narration": bool(r["narration"])} for r in records]
    write_json(session / "voiceover_script.json", output)
    print(f"Wrote {len(output)} voiceover scripts.")


# --- Phase 5: ElevenLabs voiceover ------------------------------------------

def phase_voiceover(session: Path, args: argparse.Namespace) -> None:
    require(session, "voiceover_script.json"); check_media_tools()
    key = os.getenv("ELEVENLABS_API_KEY") or os.getenv("11Labs")
    if not key: raise RuntimeError("ELEVENLABS_API_KEY is required for voiceover generation.")
    steps, audio_dir = read_json(session / "voiceover_script.json"), session / "voiceover_audio"
    if not isinstance(steps, list) or not steps: raise RuntimeError("voiceover_script.json has no steps.")
    audio_dir.mkdir(exist_ok=True); manifest = []
    for step in steps:
        index, output = step["step_index"], audio_dir / f"step_{step['step_index']}.mp3"
        body = json.dumps({"text": step["script_text"], "model_id": args.tts_model}).encode()
        request = urllib.request.Request(f"https://api.elevenlabs.io/v1/text-to-speech/{args.voice}?output_format=mp3_44100_128", data=body, headers={"xi-api-key": key, "Content-Type": "application/json", "Accept": "audio/mpeg"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=120) as response: data = response.read()
        except urllib.error.HTTPError as err:
            raise RuntimeError(f"ElevenLabs rejected step {index}: {err.read().decode(errors='replace')}") from err
        except urllib.error.URLError as err:
            raise RuntimeError(f"Could not reach ElevenLabs for step {index}: {err.reason}") from err
        if not data: raise RuntimeError(f"ElevenLabs returned empty audio for step {index}.")
        output.write_bytes(data); actual = media_duration_ms(output)
        manifest.append({"step_index": index, "title": step["title"], "script_text": step["script_text"], "target_duration_hint_ms": step["target_duration_hint_ms"], "actual_duration_ms": actual, "audio_path": str(output.relative_to(session))})
    write_json(session / "voiceover_manifest.json", manifest)
    print(f"Generated {len(manifest)} voiceover clips.")


# --- Phase 6: render ---------------------------------------------------------

def phase_render(session: Path, args: argparse.Namespace) -> None:
    require(session, "recording.webm", "outline.json", "edit_decisions.json", "voiceover_manifest.json"); check_media_tools()
    outline, decisions, manifest = (read_json(session / name) for name in ("outline.json", "edit_decisions.json", "voiceover_manifest.json"))
    steps, keep = outline.get("steps", []), [(d["start_ms"], d["end_ms"]) for d in decisions if d["action"] == "keep"]
    manifest = validate_voiceover_manifest(session, manifest, len(steps))
    temp = session / "render_tmp"; temp.mkdir(exist_ok=True); clips = []
    for entry in sorted(manifest, key=lambda item: item["step_index"]):
        step = steps[entry["step_index"]]
        spans = [(max(start, step["start_ms"]), min(end, step["end_ms"])) for start, end in keep if max(start, step["start_ms"]) < min(end, step["end_ms"])]
        if not spans: continue
        video_ms, audio_ms = sum(end - start for start, end in spans), entry["actual_duration_ms"]
        parts, labels = [], []
        for i, (start, end) in enumerate(spans):
            parts.append(f"[0:v]trim=start={start/1000}:end={end/1000},setpts=PTS-STARTPTS[v{i}]"); labels.append(f"[v{i}]")
        parts.append(f"{''.join(labels)}concat=n={len(labels)}:v=1:a=0[base]")
        if audio_ms >= video_ms: parts.append(f"[base]tpad=stop_mode=clone:stop_duration={(audio_ms-video_ms)/1000}[outv]")
        else:
            speed = min(video_ms / audio_ms, args.max_speedup); parts.append(f"[base]setpts=PTS/{speed}[speed]")
            parts.append(f"[speed]trim=end={audio_ms/1000},setpts=PTS-STARTPTS[outv]" if video_ms / speed > audio_ms + 5 else "[speed]null[outv]")
        clip = temp / f"step_{entry['step_index']}.mp4"
        result = command(["ffmpeg", "-y", "-i", str(session / "recording.webm"), "-i", str(session / entry["audio_path"]), "-filter_complex", ";".join(parts), "-map", "[outv]", "-map", "1:a", "-c:v", "libx264", "-c:a", "aac", "-shortest", str(clip)])
        if result.returncode: raise RuntimeError(f"Failed to render step {entry['step_index']}:\n{result.stderr}")
        clips.append(clip)
    if not clips: raise RuntimeError("No kept video spans could be rendered.")
    listing = temp / "_concat.txt"; listing.write_text("".join(f"file '{clip.resolve()}'\n" for clip in clips), encoding="utf-8")
    result = command(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(session / "final_video.mp4")]); listing.unlink(missing_ok=True)
    if result.returncode: raise RuntimeError(f"Failed to concatenate video:\n{result.stderr}")
    print("Wrote final_video.mp4.")


# --- Phase 7: knowledge index ------------------------------------------------

def phase_knowledge(session: Path, _: argparse.Namespace) -> None:
    require(session, "outline.json", "voiceover_manifest.json", "final_video.mp4")
    outline, manifest = read_json(session / "outline.json"), read_json(session / "voiceover_manifest.json")
    manifest = validate_voiceover_manifest(
        session, manifest, len(outline.get("steps", [])), require_audio_files=False
    )
    entries, cursor = [], 0
    for item in sorted(manifest, key=lambda entry: entry["step_index"]):
        end = cursor + item["actual_duration_ms"]; original = outline["steps"][item["step_index"]]
        entries.append({"step_index": item["step_index"], "title": item["title"], "content": item["script_text"], "original_description": original.get("description", ""), "final_start_ms": cursor, "final_end_ms": end}); cursor = end
    write_json(session / "kb_index.json", entries)
    print(f"Wrote knowledge index with {len(entries)} steps ({cursor}ms narrated duration).")


# --- Phase 8: FastAPI player and chat ---------------------------------------

class AskRequest(BaseModel): question: str
class AskResponse(BaseModel):
    answer: str
    seek_to_ms: int
    matched_step_index: Optional[int] = None
class AgentAnswer(BaseModel):
    answer: str
    matched_step_index: Optional[int] = None
    covered_by_video: bool

def relevant(question: str, entries: list[dict], top_n: int) -> list[dict]:
    if len(entries) <= top_n: return entries
    from rank_bm25 import BM25Okapi
    tokens = lambda text: re.findall(r"\w+", text.lower())
    scores = BM25Okapi([tokens(f"{e['title']} {e['content']}") for e in entries]).get_scores(tokens(question))
    return [entries[i] for i in sorted(sorted(range(len(entries)), key=lambda i: scores[i], reverse=True)[:top_n])]

def serve(session: Path, args: argparse.Namespace) -> None:
    require(session, "kb_index.json")
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from fastapi.middleware.cors import CORSMiddleware
    import uvicorn
    entries = read_json(session / "kb_index.json"); app = FastAPI(title="Demo Video Chat")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        selected = entries if args.no_retrieval else relevant(request.question, entries, args.top_n)
        context = "\n\n".join(f"STEP {e['step_index']}: {e['title']} ({e['final_start_ms']}-{e['final_end_ms']}ms)\n{e['content']}" for e in selected)
        prompt = f"""Answer only from this demo-video content. Be concise. If not covered, say so and set covered_by_video false.\n\n{context}\n\nQUESTION: {request.question}"""
        answer = generate_structured(prompt, AgentAnswer, args.provider, args.model)
        index = answer.get("matched_step_index") if answer.get("covered_by_video") else None
        found = next((e for e in entries if e["step_index"] == index), None)
        return AskResponse(answer=answer["answer"], matched_step_index=index if found else None, seek_to_ms=found["final_start_ms"] if found else 0)
    @app.get("/health")
    def health(): return {"status": "ok", "steps_loaded": len(entries)}
    @app.get("/steps")
    def steps(): return {"steps": entries}
    @app.get("/video")
    def video():
        path = session / "final_video.mp4"
        if not path.is_file(): raise HTTPException(404, "final_video.mp4 not found")
        return FileResponse(path, media_type="video/mp4")
    @app.get("/")
    def player(): return FileResponse(ROOT_DIR / "UI" / "index.html")
    print(f"Serving player and chat at http://localhost:{args.port}")
    uvicorn.run(app, host="0.0.0.0", port=args.port)


PHASES = {1: ("transcribe", ("recording.webm",), ("transcript.json",), phase_transcribe), 2: ("outline", ("transcript.json", "event-log.json"), ("outline.json",), phase_outline), 3: ("edit", ("recording.webm", "transcript.json", "outline.json"), ("edit_decisions.json",), phase_edit), 4: ("script", ("transcript.json", "outline.json", "edit_decisions.json"), ("voiceover_script.json",), phase_script), 5: ("voiceover", ("voiceover_script.json",), ("voiceover_manifest.json",), phase_voiceover), 6: ("render", ("recording.webm", "outline.json", "edit_decisions.json", "voiceover_manifest.json"), ("final_video.mp4",), phase_render), 7: ("knowledge", ("outline.json", "voiceover_manifest.json", "final_video.mp4"), ("kb_index.json",), phase_knowledge)}

def session_path(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_dir(): raise argparse.ArgumentTypeError(f"Session folder not found: {path}")
    return path

def status(session: Path) -> None:
    print(f"Session: {session}")
    print(f"Extension input: {'ready' if all((session / name).is_file() for name in ('recording.webm', 'event-log.json')) else 'waiting'} (recording.webm, event-log.json)")
    for number, (name, _, outputs, _) in PHASES.items(): print(f"Phase {number} {name:<10}: {'complete' if all((session / item).is_file() for item in outputs) else 'waiting'}")

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run the entire post-recording demo-video pipeline from one file.")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("status", "run", "serve"):
        cmd = sub.add_parser(name); cmd.add_argument("session_folder", type=session_path)
    phase = sub.add_parser("phase"); phase.add_argument("number", type=int, choices=range(1, 8)); phase.add_argument("session_folder", type=session_path)
    for cmd in (sub.choices["run"], sub.choices["serve"], phase):
        cmd.add_argument("--provider", choices=("gemini", "ollama"), default="gemini")
        cmd.add_argument("--model")
        cmd.add_argument("--whisper-model", default="medium")
        cmd.add_argument("--min-silence-ms", type=int, default=700)
        cmd.add_argument("--keep-padding-ms", type=int, default=200)
        cmd.add_argument("--tts-model", default="eleven_multilingual_v2")
        cmd.add_argument("--voice", default="JBFqnCBsd6RMkjVDRZzb")
        cmd.add_argument("--max-speedup", type=float, default=1.5)
        cmd.add_argument("--port", type=int, default=8000)
        cmd.add_argument("--top-n", type=int, default=3)
        cmd.add_argument("--no-retrieval", action="store_true")
    return p

def main() -> None:
    args = parser().parse_args()
    try:
        if args.command == "status": status(args.session_folder)
        elif args.command == "phase": PHASES[args.number][3](args.session_folder, args)
        elif args.command == "run":
            for number in range(1, 8):
                name, inputs, _, func = PHASES[number]; require(args.session_folder, *inputs); print(f"\n=== Phase {number}: {name} ==="); func(args.session_folder, args)
            print("Pipeline complete. Run `python main.py serve <session_folder>` to open the player.")
        else: serve(args.session_folder, args)
    except (RuntimeError, OSError, KeyError, ValueError) as err:
        print(f"ERROR: {err}", file=sys.stderr); raise SystemExit(1) from err

if __name__ == "__main__": main()
