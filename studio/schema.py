"""
Schema for lecture_guide.json / knowledge.json — the contract between:
  Phase 1 (Ingestion & Understanding) -> produces this
  Phase 2 (Re-voicing & Re-rendering) -> fills in the Optional Phase-2 fields
  Phase 3 (Interactive Viewer)        -> reads this, joins against a FAISS index via step_id
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class IntentTag(str, Enum):
    SETUP = "Setup/Environment"
    CONFIGURATION = "Configuration"
    IMPLEMENTATION = "Implementation"
    VERIFICATION = "Verification/Testing"
    TROUBLESHOOTING = "Troubleshooting"
    OTHER = "Other"


class Word(BaseModel):
    """A single word from the ASR transcript, with word-level timestamps."""

    text: str
    start: float  # seconds, relative to video start
    end: float
    confidence: Optional[float] = None


class ChangedRegion(BaseModel):
    """Bounding box of the tile(s) that triggered a keyframe capture.
    Reused later (Phase 2) as the cursor/click-zoom target — no separate
    CV cursor-detection model needed.
    """

    x: int
    y: int
    w: int
    h: int


class Keyframe(BaseModel):
    timestamp: float
    path: str
    changed_region: Optional[ChangedRegion] = None  # from tiled-delta trigger (Tier 2)
    ocr_text: Optional[str] = None  # title-bar / slide-title OCR, if run


class RawEvent(BaseModel):
    """Tier 1 (extension-aided capture) only. Ground-truth DOM interaction log,
    timestamped against performance.now() from recorder start.
    """

    type: Literal["click", "scroll", "input", "keydown", "navigation"]
    timestamp: float
    x: Optional[int] = None
    y: Optional[int] = None
    target_selector: Optional[str] = None
    page_url: Optional[str] = None


class RetimingInfo(BaseModel):
    """Populated in Phase 2 once re-voicing determines a duration mismatch
    against the original video segment for this step.
    """

    original_duration: float
    new_voiceover_duration: float
    strategy_used: Literal["atempo_stretch", "dead_zone_absorb", "hard_cut", "none"]
    stretch_factor: Optional[float] = None


class Step(BaseModel):
    step_id: str = Field(..., description="Stable UUID, used as the FAISS join key")
    step_number: int
    title: str
    intent: IntentTag
    t_start: float
    t_end: float

    # Index range into Video.transcript_words (assumes steps are contiguous,
    # non-overlapping in time — true given VAD-silence boundary fusion).
    transcript_word_range: tuple[int, int]
    transcript_text: str  # denormalized raw text, for convenience/readability

    keyframes: list[Keyframe] = Field(default_factory=list)
    primary_keyframe_idx: int = 0

    # --- Phase 2 fields: None until re-rendering runs ---
    rewritten_script: Optional[str] = None
    tts_audio_path: Optional[str] = None
    retiming: Optional[RetimingInfo] = None


class MacroObjective(BaseModel):
    statement: str
    source: Literal["intro_outro_slice", "step_title_refinement"]  # which pass produced it


class Video(BaseModel):
    schema_version: str = "1.0"
    video_id: str
    source_path: str
    capture_tier: Literal[1, 2]
    duration_sec: float
    language: str = "en"
    created_at: str  # ISO timestamp

    transcript_words: list[Word]  # single global word list; steps reference index ranges into this
    macro_objective: MacroObjective
    steps: list[Step]
    raw_events: Optional[list[RawEvent]] = None  # Tier 1 only

    # --- Phase 2 output: None until re-rendering runs ---
    rendered_video_path: Optional[str] = None


if __name__ == "__main__":
    # Minimal smoke test: construct a tiny valid document and round-trip it
    # through JSON to catch obvious schema issues early.
    sample = Video(
        video_id="demo-001",
        source_path="/data/raw/demo-001.mp4",
        capture_tier=2,
        duration_sec=120.0,
        created_at="2026-07-23T00:00:00Z",
        transcript_words=[
            Word(text="First,", start=0.0, end=0.4),
            Word(text="open", start=0.4, end=0.7),
            Word(text="your", start=0.7, end=0.9),
            Word(text="terminal.", start=0.9, end=1.4),
        ],
        macro_objective=MacroObjective(
            statement="Set up a new project directory.",
            source="intro_outro_slice",
        ),
        steps=[
            Step(
                step_id="step-001",
                step_number=1,
                title="Open terminal and create project directory",
                intent=IntentTag.SETUP,
                t_start=0.0,
                t_end=1.4,
                transcript_word_range=(0, 3),
                transcript_text="First, open your terminal.",
                keyframes=[
                    Keyframe(
                        timestamp=0.9,
                        path="/data/keyframes/demo-001/step_1.jpg",
                        changed_region=ChangedRegion(x=120, y=80, w=200, h=40),
                    )
                ],
            )
        ],
    )

    print(sample.model_dump_json(indent=2))