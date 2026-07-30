# Demo Recorder / AI Video Pipeline — Project Roadmap

This is the reference document for the whole project: a Chrome extension that
records SaaS demo videos with structured event logs, an AI pipeline that turns
the raw recording into an edited video with AI voiceover, and a conversational
agent that can answer questions about the video and seek to the right moment.

Each phase below lists its goal, inputs/outputs, tech stack, and a concrete
**Definition of Done (DoD)** — a checklist that should be fully satisfied
before moving to the next phase. Phases are mostly sequential (each consumes
the previous phase's output), but some later phases can be built in parallel
once their inputs exist.

---

## High-level architecture

```
[Chrome Extension]                     [Python Backend Pipeline]                [Frontend]
   recorder.js          sessions/           transcribe.py    outline.py
   background.js   -->  ├─ recording.webm -->   |                |
   content.js            └─ event-log.json      v                v
                                            transcript.json   outline.json
                                                 |                |
                                                 +----> edit.py <-+
                                                          |
                                                          v
                                                    edit_decisions.json
                                                          |
                                                 +--------+--------+
                                                 v                 v
                                            script.py         (later: render.py)
                                                 |                 |
                                                 v                 v
                                          voiceover_script.json  final_video.mp4
                                                 |                 |
                                                 v                 v
                                            voiceover.py      knowledge_base.py
                                                 |                 |
                                                 v                 v
                                          voiceover_audio/*    kb_index.json
                                                                    |
                                                                    v
                                                             chat_agent.py (FastAPI)
                                                                    |
                                                                    v
                                                          [Web player + chat UI]
```

Every phase from Stage 1 onward operates on a **session folder** (already
established in Phase 0): `sessions/session-<id>/` containing
`recording.webm` and `event-log.json`. Each later phase reads that folder and
adds its own output file(s) into it — the session folder is the shared
contract between all phases.

---

## Phase 0 — Chrome Extension Recorder ✅ DONE

**Goal:** Capture a screen+mic recording alongside a structured, timestamped
log of DOM events (clicks, input, navigation, scroll, focus), paired by a
shared session ID.

**Output:** `sessions/session-<id>/recording.webm` +
`sessions/session-<id>/event-log.json` (normalized: deduplicated
navigation bursts, low-signal focus events filtered, sorted by timestamp).

**Tech stack:** Vanilla JS, Chrome Extension Manifest V3 (service worker +
content scripts + a persistent recorder tab — no offscreen document, per the
debugging history below).

**Definition of Done:**

- [x] Extension records screen (window/screen source) + mic reliably.
- [x] Event log captures click/input/navigation/scroll/focus with element
      descriptors (tag, ariaLabel, role, testId, selector, boundingBox).
- [x] Works across same-origin iframes and SPA route changes.
- [x] Video and event log are saved into the same session folder, paired by
      session ID.
- [x] Log is normalized (deduped, filtered, sorted) before saving.

**Known limitations carried forward (not blockers, just noted for later):**

- Only screen/window sources work reliably (tab-type capture has a Chrome
  limitation with our architecture — documented in project history).
- Cross-origin iframes are invisible to the content script.
- Sensitive fields (passwords, card numbers) are redacted, but this list may
  need expanding once tested against more real SaaS products.

---

## Phase 1 — Transcription

**Goal:** Turn the recording's audio into a timestamped transcript.

**Input:** `recording.webm`

**Output:** `transcript.json` — array of `{ text, start_ms, end_ms }` segments
(sentence-level; word-level if useful later for tighter sync in Phase 5/6).

**Tech stack:**

- Python 3.11+
- `ffmpeg` (audio extraction from the `.webm` container)
- Whisper for transcription — `faster-whisper` (local, CTranslate2-based,
  good speed/accuracy trade-off) as the default; API-based Whisper as a
  fallback/comparison if local performance or accuracy is unsatisfactory.

**Definition of Done:**

- [ ] `pipeline/transcribe.py sessions/session-<id>/` extracts audio and produces
      `transcript.json` with sentence-level timestamps.
- [ ] Silence/dead-air produces no spurious transcript segments.
- [ ] Verified against at least 2-3 real recordings of varying audio quality.
- [ ] Runtime is acceptable for typical demo lengths (target: transcription
      time roughly ≤ recording length on your laptop's hardware — revisit if
      not, since this affects whether local Whisper is viable long-term).

---

## Phase 2 — Semantic Understanding / Objective Extraction

**Goal:** Infer the overall objective and a structured step outline from the
transcript + normalized event log — turning "a video with some clicks" into
"a tutorial on setting up X, with steps A, B, C," each mapped to a time range.

**Input:** `transcript.json` + `event-log.json`

**Output:** `outline.json` — `{ objective: string, steps: [{ title,
description, start_ms, end_ms, related_event_indices }] }`

**Tech stack:**

- Python
- LLM call — local via Ollama (e.g. a 7-14B instruct model) if the task
  proves tractable for a smaller model once tested, or an API model
  (Claude/GPT) if outline quality needs it. This is the first real test of
  the "small local model where feasible" question — decide empirically here,
  not upfront.
- Simple prompt-engineering harness (no framework needed yet — a single
  well-structured prompt + JSON-mode/structured output is sufficient at
  this scale).

**Definition of Done:**

- [ ] Given transcript + event log, produces a coherent, human-readable
      outline that correctly reflects what the demo actually did (validated
      manually against 3-5 real recordings).
- [ ] Steps are correctly time-bounded (no gaps/overlaps that don't make
      sense).
- [ ] Local-vs-API model decision made and documented, based on actual
      output quality comparison, not assumption.

---

## Phase 3 — Edit Decision Generation

**Goal:** Decide what to cut (dead air, mistakes, redundant re-explanations)
and what to keep, without touching content yet — pure decision-making.

**Input:** `transcript.json` + `outline.json` + audio waveform (for
silence/pause detection)

**Output:** `edit_decisions.json` — ordered list of `{ start_ms, end_ms,
action: "keep"|"cut" }` segments.

**Tech stack:**

- Python, `pydub` or raw `numpy` on the extracted audio for silence/energy
  detection (rule-based layer).
- LLM pass over the transcript for semantic cuts (detecting restarts,
  "wait let me redo that," redundant explanations) — same model choice as
  Phase 2.

**Definition of Done:**

- [ ] Silence/dead-air above a configurable threshold is correctly flagged
      for cutting.
- [ ] Obvious verbal restarts/mistakes are correctly flagged (validated
      manually).
- [ ] Output EDL, when naively applied (cut the "cut" segments), produces a
      noticeably tighter video without losing meaning — validated by
      actually watching a naive cut, not just inspecting the JSON.

---

## Phase 4 — Script Rewriting

**Goal:** Rewrite the kept narration into a cleaner, more concise script per
step, ready to be voiced.

**Input:** `edit_decisions.json` (kept segments) + `outline.json`

**Output:** `voiceover_script.json` — `{ step_id, script_text,
target_duration_hint_ms }` per step.

**Tech stack:** Python, same LLM as Phase 2/3.

**Definition of Done:**

- [ ] Rewritten script reads naturally when read aloud (manual check).
- [ ] Preserves all technical accuracy from the original narration — no
      hallucinated steps or details not present in the transcript/outline.
- [ ] Script length per step is roughly compatible with the original
      segment's duration (avoids setting up an impossible sync problem for
      Phase 5/6 — flag any step where rewritten length diverges heavily).

---

## Phase 5 — AI Voiceover Generation

**Goal:** Generate synthesized audio for the rewritten script.

**Input:** `voiceover_script.json`

**Output:** `voiceover_audio/step_<n>.mp3` (or similar) + actual duration per
clip.

**Tech stack:** Python, TTS API (ElevenLabs or PlayHT are the strongest
options for natural-sounding narration; OpenAI TTS as a cheaper alternative
to evaluate).

**Definition of Done:**

- [ ] Voiceover audio generated for every step, sounds natural.
- [ ] Actual generated durations captured and stored alongside the script
      (needed by Phase 6 for retiming).
- [ ] Cost per typical demo video measured and acceptable for the intended
      usage volume.

---

## Phase 6 — Video Assembly / Rendering

**Goal:** Produce the final edited video — applying cuts, syncing new
voiceover audio (retiming segments as needed), and adding zoom/pan/highlight
effects using the click coordinates already captured in the event log.

**Input:** `recording.webm` + `edit_decisions.json` + `voiceover_audio/*` +
`event-log.json` (for click coordinates → zoom targets)

**Output:** `final_video.mp4`

**Tech stack:** Python, `ffmpeg` (cutting, retiming, zoom/pan, caption
burn-in) — likely driven via `ffmpeg-python` or direct subprocess calls
rather than `moviepy`, since precise frame-accurate retiming and zoom
keyframing is easier to control directly in ffmpeg filter graphs.

**Definition of Done:**

- [ ] This is the hardest phase in the whole pipeline — the retiming
      strategy (stretch video segments vs. pad with holds vs. accept minor
      audio-video drift) needs to be **decided and documented here**, not
      left implicit.
- [ ] Final video plays cleanly, audio/video reasonably in sync throughout.
- [ ] Zoom/highlight on click targets is visually correct (uses the
      `boundingBox` data from the event log).
- [ ] Validated against at least 2-3 full end-to-end recordings.

---

## Phase 7 — Knowledge Base Construction

**Goal:** Build a queryable, timestamp-tagged representation of the final
video's content, for the conversational agent to retrieve from.

**Input:** `outline.json` + `transcript.json`, re-mapped onto **final video**
timestamps (since editing in Phase 3/6 shifts everything).

**Output:** `kb_index.json` (or a lightweight vector store, e.g. a local
`sqlite` + `sqlite-vec`, or `chromadb` if retrieval quality needs embeddings
rather than keyword match — start simple, upgrade only if needed).

**Tech stack:** Python. For a single-video knowledge base at this scale,
simple keyword/substring matching against step chunks may be entirely
sufficient — don't reach for a vector DB before confirming it's needed.

**Definition of Done:**

- [ ] Every step/chunk correctly tagged with its **final-video** timestamp
      range (not the original raw-recording timestamp).
- [ ] Given a sample question, retrieval returns the correct chunk in a
      manual spot-check across 5-10 test questions per video.

---

## Phase 8 — Conversational Agent

**Goal:** Answer user questions about the video and return a timestamp to
seek to.

**Input:** user question + `kb_index.json`

**Output:** `{ answer: string, seek_to_ms: number }`

**Tech stack:** Python, FastAPI (a small local API server), same LLM choice
as earlier phases for answer generation.

**Definition of Done:**

- [ ] `/ask` endpoint returns a correct answer + correct timestamp for a set
      of test questions per video (manual spot-check, aim for high accuracy
      since a wrong seek target is worse than no seek at all).
- [ ] Handles "I don't know" gracefully when a question isn't covered by the
      video, rather than hallucinating an answer.

---

## Phase 9 — Player Integration (Frontend)

**Goal:** A usable web UI — video player + chat interface, where asking a
question seeks the video to the right moment.

**Input:** `final_video.mp4` + the Phase 8 API

**Tech stack:** JS/React (or plain HTML/JS if keeping it minimal), a
`<video>` element wrapped with a `seekTo(ms)` control, a chat panel calling
the FastAPI backend.

**Definition of Done:**

- [ ] Video plays correctly in-browser.
- [ ] Asking a question in chat displays an answer and visibly seeks the
      video to the right timestamp.
- [ ] End-to-end demo: record with the extension → run the full backend
      pipeline → open the player → ask a question → confirm the whole
      chain works without manual intervention at any step.

---

## Explicitly out of scope for now (revisit later, not blockers)

- Multi-user / auth / cloud storage / billing (this roadmap targets a
  working single-user local prototype first).
- Desktop-app (non-browser) SaaS demoing — deliberately scoped out per the
  earlier decision to focus on web-based SaaS products via the browser
  extension.
- Scaling the pipeline for concurrent/multiple users.

---

## Consolidated tech stack reference

| Layer                                   | Choice                                                                 |
| --------------------------------------- | ---------------------------------------------------------------------- |
| Recorder                                | Vanilla JS, Chrome Extension MV3                                       |
| Backend language                        | Python 3.11+                                                           |
| Audio extraction                        | ffmpeg                                                                 |
| Transcription                           | faster-whisper (local) or Whisper API                                  |
| Understanding / editing / scripting LLM | Ollama (local) or Claude/GPT API — decide empirically in Phase 2       |
| TTS                                     | ElevenLabs / PlayHT / OpenAI TTS                                       |
| Video rendering                         | ffmpeg (direct or via ffmpeg-python)                                   |
| Knowledge base                          | Simple JSON/keyword index first; sqlite-vec or chromadb only if needed |
| Chat API                                | FastAPI                                                                |
| Frontend                                | React (or plain HTML/JS)                                               |

## How to use this document

Treat each phase's Definition of Done as a gate: don't start the next phase
until the current one's DoD is fully checked off (or you've made a
deliberate, documented decision to proceed with a known gap). Update this
file directly as decisions get made (e.g. once Phase 2's local-vs-API choice
is settled, note it here) so it stays the single source of truth for project
direction across sessions.
