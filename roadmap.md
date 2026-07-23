# AI Demo Video Pipeline — Project Roadmap

> Trupeer-style raw-recording → polished-video pipeline, plus a LiveKit-based conversational agent that can answer questions about the video and seek to the relevant moment.
> Keep this file updated as we go — check off items, add notes under "Decisions Log", and log anything that changes scope under "Open Questions."

**Status legend:** `[ ]` not started · `[~]` in progress · `[x]` done

---

## Tech Stack (locked in)

| Layer                                                    | Choice                                                                               | Notes                                                                                                             |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| LLM (understanding, script rewrite, retrieval-answering) | Gemini (API credits)                                                                 | one provider across phases for prompt/schema consistency                                                          |
| Transcription                                            | faster-whisper INT8 (local)                                                          | `distil-whisper-large-v3` (EN) or `large-v3-turbo` (multi-lang); word-level timestamps via native cross-attention |
| VAD                                                      | Silero VAD (local, ONNX, ~2MB)                                                       | strips dead air before ASR — 20-40% speedup, cuts hallucinations                                                  |
| STT (live Q&A, viewer)                                   | local, reuse existing demo-agent stack                                               |                                                                                                                   |
| TTS (re-voice + live agent voice)                        | Cartesia (API)                                                                       | switched from local — speed/quality tradeoff favors API for now                                                   |
| Macro-objective / segmentation SLM                       | Gemini Flash (or local `Phi-4 Mini` / `Qwen3-4B` if cost becomes a concern at scale) | small, cheap calls only — never full-transcript                                                                   |
| Schema enforcement                                       | Pydantic / Instructor                                                                | structured output for step titles, time windows, intent tags                                                      |
| OCR                                                      | RapidOCR / Tesseract 5.5                                                             | keyframe title extraction                                                                                         |
| Vector store (retrieval)                                 | FAISS (local)                                                                        | reuse pattern from plagiarism-checker project                                                                     |
| Real-time transport                                      | LiveKit Agents                                                                       | reuse existing room/data-channel patterns from demo-agent                                                         |
| Video render                                             | ffmpeg (+ Remotion if visual polish needs outgrow ffmpeg filters)                    | start with ffmpeg, escalate only if needed                                                                        |
| Frontend player                                          | plain `<video>` + LiveKit data channel for `seek_to` control                         | no need to stream video over CDP/LiveKit video track — it's a static file                                         |

**Target environment per component:** Ingestion & Understanding (Phase 1) → **Laptop** (batch, local). Interactive Viewer (Phase 3) → **Laptop** first for dev, **GCP VM** later if we need to host it for others to view.

**Resource targets (Tier 2 / raw-upload path):** <2.0GB peak RAM/VRAM · 50-90x real-time throughput (1hr video in ~1-2 min) · ~95% cost reduction vs. native multimodal video-LLM approaches. Treat these as v1 targets to validate empirically once built, not guarantees.

---

## Capture Tiers

Two distinct capture paths, since the product needs to support both "record with our tool" and "upload anything":

| Tier                         | Input                                                                                                                     | Timing/intent cues                                                     | Fidelity                                         |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- | ------------------------------------------------ |
| **Tier 1 — Extension-aided** | video + `events.json` (clicks, scroll, DOM targets, nav, all timestamped against `performance.now()` from recorder start) | ground-truth — trivial, reliable step segmentation and zoom targeting  | high, cheap to compute                           |
| **Tier 2 — Raw upload**      | video only (existing recordings, lecture videos, third-party demos)                                                       | CV/audio-inferred — tiled frame-delta + VAD + SLM segmentation (below) | lower fidelity, zero friction, works on anything |

Tier 2 is the broader differentiator (Trupeer only really supports its own Tier-1-style recorder) and is the current design focus.

---

## Phase 0 — Foundations

- [x] Design `knowledge.json` schema — `studio/schema.py`, Pydantic `Video` model (also used pre-Phase-2 as the `lecture_guide.json` shape; Phase-2 fields are `Optional` and `None` until re-rendering runs)
- [ ] Confirm local STT model/pipeline reused from existing demo-agent stack
- [ ] Set up repo structure: `studio/` (Phase 1-2) and `viewer/` (Phase 3) as separate, independently runnable modules
- [ ] Build extension skeleton for Tier 1 (MV3: `tabCapture`/`getDisplayMedia` + content-script DOM event logging + `events.json` export) — lower priority than Tier 2, but keep schema compatible with it

## Phase 1 — Ingestion & Understanding (Tier 2 / raw-upload path)

Goal: raw video in → `lecture_guide.json` out (steps, intents, timestamps, keyframes). No re-voicing or re-rendering yet — that's deferred to Phase 2.

**Visual sampling (scene detection)**

- [ ] FFmpeg low-res pipe: 320x180 grayscale @ 1fps -> RAM
- [ ] 8x8 tiled delta: flag change when max(delta_tile) > 12-15%
- [ ] **Capture `changed_region: [x,y,w,h]` from the triggering tile(s)** — reuses the delta computation to give a rough bounding box for cursor/click-zoom targeting later, no separate CV model needed
- [ ] Debounce buffer (1.5-2.0s) before snapping full-res keyframe — filters typing jitter
- [ ] Test against a facecam-overlay recording early — constant facial motion in a fixed region can trip the delta threshold continuously; crop/mask that region before delta computation if needed
- [ ] Calibrate tile-threshold and debounce constants against real footage (treat initial numbers as v1, not final)

**Audio extraction & transcription**

- [ ] FFmpeg -> 16kHz mono WAV (pcm_s16le)
- [ ] Silero VAD pass — strip silence before ASR
- [ ] faster-whisper INT8 pass with word_timestamps=True
- [ ] Note: word-level alignment has ~+/-100-200ms drift — fine for step-level seeking, not for tight A/V sync elsewhere

**Macro objective extraction**

- [ ] 90/10 slicing: first 120s + last 60s of transcript
- [ ] OCR keyframe #1 for slide/window title (prefer OCR-ing the title bar specifically for terminal/IDE-heavy content, not the whole frame — no "title slide" exists there)
- [ ] SLM call (~300 tokens: sliced transcript + OCR) -> single-sentence objective JSON
- [ ] **Second-pass refinement**: after step segmentation exists, feed just the step titles (~20-50 tokens/step, not full transcript) back through the SLM to sanity-check/refine the macro objective — catches cases where intro/outro heuristic misses (rambling intros, "like and subscribe" outros — common in unedited raw recordings)

**Semantic segmentation & intent tagging**

- [ ] Boundary fusion: correlate keyframe timestamps with VAD silence pauses (>1.5s) for high-confidence split points
- [ ] Text-only SLM chunking: time-bracketed transcript blocks + macro-objective anchor -> step titles/intents
- [ ] Pydantic/Instructor schema enforcement on output
- [ ] Intent taxonomy: Setup/Environment, Configuration, Implementation, Verification/Testing, Troubleshooting, **+ `Other` catchall** (needed once content extends beyond dev tutorials — cooking videos, sales demos, etc. won't fit the 5 fixed categories cleanly)
- [ ] Emit `lecture_guide.json` (macro_objective, total_duration, steps[] with title/intent/t_start/t_end/keyframe_path/changed_region/transcript)

## Phase 2 — Re-voicing & Re-rendering (deferred — starts once Phase 1 output is trustworthy)

Now that intent/steps are known from Phase 1, tackle turning them into a polished video.

- [ ] Rewrite script per step (Gemini): strip fillers, tighten phrasing, preserve factual content
- [ ] Re-voice per step (Cartesia)
- [ ] Re-time: reconcile new audio duration vs. original video duration per step
  - [ ] mild atempo stretch (<=15%) as first pass
  - [ ] frame-diff "dead zone" detection to absorb remaining slack
  - [ ] hard-cut fallback for large mismatches
- [ ] Visual polish: cursor-follow zoom (using `changed_region` from Phase 1), click highlights, subtitles — ffmpeg filters (zoompan, drawbox) first, escalate to Remotion only if insufficient
- [ ] Render final composite mp4
- [ ] Extend `lecture_guide.json` -> `knowledge.json` with rendered-video metadata + embeddings for retrieval

## Phase 3 — Interactive Viewer (LiveKit, real-time)

- [ ] Stand up LiveKit agent skeleton (reuse demo-agent scaffolding)
- [ ] Build FAISS index from `knowledge.json` step chunks at load time (each step = one self-contained RAG document)
- [ ] Implement STT -> retrieve -> Gemini-answer -> TTS loop
- [ ] Implement `seek_to_timestamp` tool call (analogous to `navigable_flows` pattern) — constrain to valid step boundaries
- [ ] Intent-metadata filtering on retrieval (e.g. route "how do I fix this error" queries to Troubleshooting-tagged steps)
- [ ] Frontend: <video> player + LiveKit data channel listener for seek_to messages + keyframe card display alongside text answers
- [ ] Wire up chat/transcript sidebar (reuse demo-chat.js HUD pattern) for text-visible Q&A alongside voice

## Phase 4 — Integration & Polish

- [ ] End-to-end test: raw recording in -> lecture_guide.json -> polished video -> working Q&A agent out
- [ ] Tune re-timing quality (highest-risk step — budget extra iteration time here)
- [ ] Tune retrieval quality (chunk granularity, embedding choice)
- [ ] Package for demo / decide on GCP VM deployment for the viewer if needed
- [ ] Validate resource/throughput targets against real footage

---

## Decisions Log

- LLM: Gemini for understanding/rewrite/retrieval-answering, for schema/prompt consistency
- Transcription: faster-whisper INT8, local, with Silero VAD pre-pass
- TTS: Cartesia (API) — reversed earlier "local" stance for re-voice + live agent voice
- Video transport for viewer: static file + data channel seek, not CDP/LiveKit video streaming (unlike the Karumi-style live-browser-agent project)
- Two capture tiers: Tier 1 (extension, event-log ground truth) and Tier 2 (raw upload, CV/audio-inferred) — Tier 2 is the current build focus since it's the broader/harder differentiator
- Tier 2 pipeline follows the "cheapest tool per sub-problem" plan: tiled frame-delta (not full-frame SSIM) for scene detection, VAD-before-ASR, 90/10 slicing + SLM (not full-transcript LLM) for macro objective
- changed_region captured during tile-delta computation, reused later for cursor/click-zoom targeting in Phase 2 — avoids needing a separate CV cursor-detection model
- Re-voicing/re-rendering (Phase 2) explicitly deferred until Phase 1 (intent + step understanding) is solid — sequencing decision, not a scope cut
- Visual polish: start with ffmpeg filters only; escalate to Remotion only if ffmpeg proves insufficient
- Intent taxonomy includes an Other catchall to avoid force-fitting non-dev-tutorial content (cooking, sales demos, general lectures)

## Open Questions

- Calibration values (12-15% tile threshold, 1.5-2s debounce, 1.5s VAD silence-boundary) need validation against real footage before being trusted
- Whether local SLM (Phi-4 Mini / Qwen3-4B) becomes necessary at scale vs. staying on Gemini Flash for cost reasons
