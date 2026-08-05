# Experiments Roadmap — Testing Pipeline Alternatives

This is a companion document to `ROADMAP.md` (the v1 build plan, mostly
complete). Where `ROADMAP.md` tracks "what shipped and why," this tracks
"what we're testing as alternatives, and whether it's worth switching."

## Scope

**Staying untouched:** Phase 0 (extension — already has the viewport-event
addition needed for zoom/pan, no further changes needed), Phase 1
(transcription — Whisper `medium` confirmed good), Phase 9 (frontend).

**Under test:**
| Phase | Current | Testing |
|---|---|---|
| 6 — Rendering | Retiming validated; zoom/pan built but **untested** | Validate zoom/pan against a real recording |
| 2 — Outline | Gemini `gemini-2.5-flash` | Local LLM (Qwen 2.5 1.5B → Qwen Coder 8B → Llama 3.1 later) |
| 3 — Edit Decisions | Gemini `gemini-2.5-flash` | Local LLM (same models) |
| 4 — Script Rewriting | Gemini `gemini-2.5-flash` | Local LLM (same models) |
| 5 — Voiceover | Gemini TTS | ElevenLabs + a local TTS engine |
| 7 — Knowledge Base | Full-context stuffing | Real retrieval (keyword/BM25 first) |
| 8 — Chat Agent | Gemini `gemini-2.5-flash`, full-context | Local LLM (same models), against Phase 7's new retrieval output |

**Execution order:** **Phase 6 first** (validate zoom/pan — this is the one
item here that's already-built code waiting on a fresh recording, not a new
experiment to design, so it's the quickest to close out and doesn't block
or get blocked by anything else). Then Phase 2 → 3 → 4 → **7** → 8 (Track
A's local-LLM testing, per your stated order, with Phase 7 slotted in
before Phase 8 — see the dependency note below; flag if you'd rather test
Phase 8 against the old full-context approach first and Phase 7's
retrieval separately). Phase 5 (TTS) is independent and can happen anytime,
in parallel with everything else.

---

## Phase 6: Zoom/Pan Validation

**Goal:** confirm the zoom/pan implementation (coordinate calibration via
the `viewport` event + scale/crop animation on click targets, layered
before the existing retiming logic) actually works against a real
recording — it was built and syntax-checked but never run, since no new
recording was possible at the time.

**What to do:** record a fresh session with the current extension
(already has the `viewport` event capture — no extension changes needed),
then run the full pipeline through `render.py` (zoom enabled by default,
`--no-zoom` available as an instant fallback if it's broken).

**Most likely things to need fixing, in rough order of likelihood** (per
the original implementation notes in `ROADMAP.md`):

1. The vertical offset calibration (assumes all extra vertical space in
   the video vs. viewport is browser chrome on top — chrome height varies
   by OS/browser, so this is the single most likely source of a
   miscalibrated zoom target).
2. Zoom timing/pacing feeling off (too fast/slow, or centered wrong).
3. Recording via "screen" instead of "window" capture breaking the
   calibration assumption entirely (worth double-checking which was used).

**Definition of Done:** matches `ROADMAP.md`'s existing (unchecked) Phase 6
zoom item — zoom/highlight on click targets visually correct, validated
against a real recording, not just theoretically sound.

---

## Track A: Local LLM (Phases 2, 3, 4, 8)

**Shared technical approach for all four:** Ollama, serving your
already-downloaded Qwen 2.5 1.5B and Qwen 2.5 Coder 8B (Llama 3.1 later),
using Ollama's **native structured-output support** (the `format` parameter
accepts a JSON schema derived directly from the same Pydantic models
already used for the Gemini calls — `Outline`, `SemanticCuts`,
`RewrittenScript`, `AgentAnswer`). This means each script's _prompt and
schema_ stay identical between providers — only the client call underneath
changes, via a small provider-switch (`--provider gemini|ollama` flag) so
both paths stay runnable side by side for direct comparison, not a
one-way replacement.

**Comparison methodology (same for all four phases):**

1. Run the SAME session's input through both the Gemini path (existing) and
   the local-model path (new), producing two outputs.
2. Compare on three axes: **accuracy** (does it get the facts/timestamps
   right — manual read-through, same as we've done for every phase so
   far), **latency** (wall-clock time per call), **and whether it needs a
   retry/failure fallback** (smaller local models are more prone to
   malformed structured output than Gemini).
3. Decision rule: switch to local only if accuracy is comparably good —
   cost/privacy benefits don't matter if the outline/edit-decisions/script
   quality visibly degrades. Latency is a secondary factor (a local model
   that's slower but accurate is still worth having as a private/offline
   fallback option, not necessarily the new default).

### Phase 2 — Outline (local LLM)

**Goal:** does a 1.5B or 8B local model produce an outline comparable to
Gemini flash's (which correctly pulled "AI Careers Mixer: Delhi Edition"
from the event log — that's the bar).
**Definition of Done:** side-by-side outline comparison on at least one
real session; documented verdict (switch / keep Gemini / keep both as
options) recorded back in this file.

### Phase 3 — Edit Decisions (local LLM)

**Goal:** can a local model reliably do the semantic-cut-detection task
(spotting restarts/redundancy) — this is a subtler judgment call than
Phase 2's more mechanical outline-building, so worth watching for
over-flagging (cutting things that shouldn't be cut) or under-flagging.
**Definition of Done:** side-by-side comparison of flagged cut spans;
verdict recorded.

### Phase 4 — Script Rewriting (local LLM)

**Goal:** does the rewritten narration still read naturally and preserve
technical accuracy (no hallucinated details) when written by a local model.
**Definition of Done:** side-by-side script comparison; verdict recorded.

### Phase 8 — Chat Agent (local LLM)

**Goal:** re-run the same three test questions that validated Phase 8
originally (a clear question, a partially-covered one, a typo'd one)
against the local model, once Phase 7's retrieval is in place.
**Definition of Done:** all three test cases still produce correct
answers + correct/null seek behavior with the local model; verdict
recorded.

---

## Track B: Voiceover Alternatives (Phase 5)

Two separate sub-experiments, both compared against the existing Gemini
TTS baseline:

### ElevenLabs

**Goal:** confirm or refute the original "80-90% of ElevenLabs' quality"
assumption made when Gemini TTS was chosen, by actually listening
side-by-side rather than relying on benchmark claims.
**Tech:** ElevenLabs API — new account/API key needed (not yet set up).
**Definition of Done:** same script, both engines, direct listening
comparison; documented verdict including the real cost-per-minute
difference observed.

### Local TTS

**Goal:** test a fully offline option — zero per-call cost, but
historically more variable quality than cloud TTS.
**Tech:** candidates to try — Piper (lightweight, fast, decent quality) or
Coqui XTTS (heavier, more natural-sounding, supports voice cloning).
Worth trying Piper first given it's the lower-effort setup; only reach for
XTTS if Piper's quality isn't good enough.
**Definition of Done:** same script, generated locally, compared against
both Gemini TTS and (if tested) ElevenLabs; verdict recorded.

---

## Track C: Real Retrieval (Phase 7)

**Goal:** replace full-context stuffing with actual retrieval, to reduce
token usage per chat question — worthwhile once demos get long enough that
sending every step's content on every single question becomes wasteful.

**Approach:** start with **keyword/BM25 scoring** against `kb_index.json`'s
`content` field (simple, no new infrastructure, no embeddings model
needed) — rank steps by relevance to the question, send only the top N
(e.g. top 2-3) to the LLM instead of the full list. Only escalate to a
real vector store (`sqlite-vec`/`chromadb`) if keyword matching proves too
imprecise once tested against real questions — per the original "don't
reach for a vector DB before confirming it's needed" principle.

**Definition of Done:**

- Re-run Phase 8's original three test questions (clear / partial / typo)
  against the NEW retrieval-based context instead of full-context stuffing
  — must still produce correct answers and correct seek behavior.
- Confirm token usage per request actually drops (compare prompt sizes
  before/after) — the whole point of this track.

---

## How to use this document

Same convention as `ROADMAP.md`: check off each Definition of Done as
experiments complete, and record the actual verdict (switch / keep
existing / keep both as configurable options) directly in this file so
the decision and its reasoning are preserved, not just the fact that a
test happened.
