# Demo Video Editor

This Agent is a prototype workflow for turning a screen-recorded software demo into an edited video with AI-generated narration, a searchable knowledge base, and a chat interface that can answer questions about the final video.

The project combines:

- a Chrome extension that records the screen, microphone, and DOM interaction events
- a Python pipeline that transcribes, outlines, edits, rewrites narration, generates voiceover, and renders the final video
- a FastAPI-based web player and chat API for reviewing the finished session

---

## What this project does

The repository implements an end-to-end "demo video production" pipeline:

1. Record a software demo with the browser extension
2. Transcribe the spoken narration
3. Infer the demo objective and structure the recording into steps
4. Decide which parts to cut for a tighter edit
5. Rewrite the retained narration for voiceover
6. Generate AI voiceover audio
7. Render the final edited video
8. Serve the final video and chat experience locally

---

## Project structure

```text
branch3_agent/
├── main.py                  # CLI entry point for the pipeline
├── requirements.txt        # Python dependencies
├── roadmap.md              # detailed implementation roadmap
├── chat/                   # FastAPI chat API and retrieval logic
├── edits/                  # edit decision generation and rendering
├── extension/              # Chrome extension recorder
├── narration/              # script rewriting and voiceover generation
├── pipeline/               # transcription and outline generation
├── sessions/               # session folders produced by the pipeline
├── UI/                     # local web UI for the player/chat experience
```

---

## Core workflow

### Phase 0 — Recording
The Chrome extension captures:

- screen/window video
- microphone audio
- structured event logs such as clicks, input, navigation, scroll, and focus

The outputs are stored under a session folder such as:

```text
sessions/session-<id>/
├── recording.webm
└── event-log.json
```

### Phases 1–7 — Processing pipeline
Run the pipeline from the repository root:

```bash
python main.py run <session_folder>
```

This runs the phases in order and writes session artifacts such as:

- transcript.json
- outline.json
- edit_decisions.json
- voiceover_script.json
- voiceover_manifest.json
- final_video.mp4
- kb_index.json

### Phase 8 — Local player and chat
Start the local web player and question-answer API:

```bash
python main.py serve <session_folder>
```

Then open the local address shown by the server, typically on port 8000.

---

## Prerequisites

### Python
- Python 3.11+
- pip

### System tools
- ffmpeg and ffprobe must be installed and available on your PATH

On macOS:

```bash
brew install ffmpeg
```

### Optional services
The project uses several external services depending on the phase:

- Gemini for outline generation
- Ollama for semantic edit decisions, narration rewriting, and chat retrieval
- ElevenLabs for voiceover audio generation

Install and run Ollama locally if you want the full local workflow:

```bash
ollama serve
ollama pull phi4-mini
ollama pull embeddinggemma
```

---

## Installation

Clone the repository, then install the Python dependencies:

```bash
cd branch3_agent
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a local environment file with your API keys:

```bash
cp .env.example .env
```

If the file does not exist yet, create `.env` manually and include values such as:

```bash
GEMINI_KEY=your_gemini_key
ELEVENLABS_API_KEY=your_elevenlabs_key
# or use the legacy key name used by the project:
# 11Labs=your_elevenlabs_key
```

---

## Running the recorder extension

1. Open Chrome and navigate to `chrome://extensions`
2. Enable Developer mode
3. Click "Load unpacked"
4. Select the `extension/` folder from this repository
5. Click the extension icon to open the recorder tab

The extension writes the recording and event log into a session folder under `sessions/`.

---

## Running the pipeline

### Check session status

```bash
python main.py status <session_folder>
```

### Run the whole pipeline

```bash
python main.py run <session_folder>
```

### Run a single phase

```bash
python main.py phase 2 <session_folder>
```

### Render a preview of the cut decisions

```bash
python main.py preview <session_folder>
```

---

## Local chat and player

Start the Phase 8 API and UI:

```bash
python main.py serve <session_folder>
```

The server exposes:

- `/` for the player UI
- `/health` for health checks
- `/ask` for question-answer requests

Example request:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What did the demo show?"}'
```

---

## Notes and limitations

This is a research/prototype project, so several pieces are intentionally lightweight:

- the recorder uses a Chrome extension and local browser APIs
- transcription and outline creation depend on external model services
- rendering is driven by ffmpeg and is designed as a practical prototype rather than a full production-grade editor
- the final chat agent answers only from the generated video content and retrieved knowledge base

---
