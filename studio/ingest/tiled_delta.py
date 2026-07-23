"""
Visual sampling / scene detection for Phase 1 (Tier 2 raw-upload path).

Approach: 8x8 tiled frame-delta on a cheap 320x180 grayscale @1fps stream,
piped directly from ffmpeg (no intermediate frame files). A change event
opens a debounce window; once the frame goes quiet for `debounce_seconds`,
a full-res keyframe is snapped at the *last changed* timestamp, with
`changed_region` set to the bounding box of every tile that crossed
threshold during the event.

Usage:
    from studio.ingest.tiled_delta import detect_keyframes
    keyframes = detect_keyframes("input.mp4", out_dir="data/keyframes/demo-001")
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# --- low-res sampling params ---
SAMPLE_WIDTH = 320
SAMPLE_HEIGHT = 180
SAMPLE_FPS = 1
GRID = 8  # 8x8 tiles
TILE_W = SAMPLE_WIDTH // GRID
TILE_H = SAMPLE_HEIGHT // GRID

# --- tunables (v1 — flagged in roadmap for calibration against real footage) ---
TILE_CHANGE_THRESHOLD = 0.13  # 13%, mid of the 12-15% range
DEBOUNCE_SECONDS = 1.75  # mid of the 1.5-2.0s range


@dataclass
class ChangeEvent:
    """Tracks an in-progress or completed change event across frames,
    for debounce + changed_region bounding box accumulation."""

    first_ts: float
    last_ts: float
    tiles_touched: set[tuple[int, int]] = field(default_factory=set)

    def bounding_box(self) -> tuple[int, int, int, int]:
        """Bounding box of touched tiles, in ORIGINAL full-res pixel space.
        Caller must scale by (orig_w / SAMPLE_WIDTH, orig_h / SAMPLE_HEIGHT).
        """
        rows = [r for r, c in self.tiles_touched]
        cols = [c for r, c in self.tiles_touched]
        min_c, max_c = min(cols), max(cols)
        min_r, max_r = min(rows), max(rows)
        x = min_c * TILE_W
        y = min_r * TILE_H
        w = (max_c - min_c + 1) * TILE_W
        h = (max_r - min_r + 1) * TILE_H
        return x, y, w, h


@dataclass
class DetectedKeyframe:
    timestamp: float
    changed_region: tuple[int, int, int, int] | None  # in original-resolution pixel space


def _ffprobe_dimensions(video_path: str) -> tuple[int, int]:
    """Get original video width/height, needed to scale changed_region
    from sample-resolution tile coords back to full-res pixel coords."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "csv=s=x:p=0",
            video_path,
        ],
        capture_output=True, text=True, check=True,
    )
    w_str, h_str = result.stdout.strip().split("x")
    return int(w_str), int(h_str)


def _stream_low_res_frames(video_path: str):
    """Yields (timestamp, frame) where frame is a (H, W) uint8 grayscale numpy array,
    piped directly from ffmpeg without writing intermediate files."""
    frame_size = SAMPLE_WIDTH * SAMPLE_HEIGHT  # 1 byte/pixel, gray8

    cmd = [
        "ffmpeg", "-i", video_path,
        "-vf", f"fps={SAMPLE_FPS},scale={SAMPLE_WIDTH}:{SAMPLE_HEIGHT},format=gray",
        "-f", "rawvideo",
        "-loglevel", "error",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None

    frame_idx = 0
    try:
        while True:
            raw = proc.stdout.read(frame_size)
            if len(raw) < frame_size:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(SAMPLE_HEIGHT, SAMPLE_WIDTH)
            timestamp = frame_idx / SAMPLE_FPS
            yield timestamp, frame
            frame_idx += 1
    finally:
        proc.stdout.close()
        proc.wait()


def _tile_deltas(prev: np.ndarray, curr: np.ndarray) -> np.ndarray:
    """Returns an (8,8) array of normalized mean-abs-diff per tile, in [0,1]."""
    # SAMPLE_HEIGHT (180) isn't evenly divisible by GRID (8); crop to the
    # exact tileable region (176x320) before reshaping. The few leftover
    # rows are insignificant for scene-change detection.
    cropped_prev = prev[: GRID * TILE_H, : GRID * TILE_W]
    cropped_curr = curr[: GRID * TILE_H, : GRID * TILE_W]
    diff = np.abs(cropped_curr.astype(np.int16) - cropped_prev.astype(np.int16)).astype(np.float32)
    # reshape into (GRID, TILE_H, GRID, TILE_W) and mean over the tile axes
    reshaped = diff.reshape(GRID, TILE_H, GRID, TILE_W)
    tile_means = reshaped.mean(axis=(1, 3)) / 255.0
    return tile_means  # shape (GRID, GRID)


def _extract_full_res_keyframe(video_path: str, timestamp: float, out_path: Path) -> None:
    """Seeks the ORIGINAL (full-res) video and grabs a single frame — cheap,
    since it's one frame rather than a full re-decode of the low-res stream."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{timestamp:.3f}",
        "-i", video_path,
        "-frames:v", "1",
        "-loglevel", "error",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def detect_keyframes(
    video_path: str,
    out_dir: str,
    tile_threshold: float = TILE_CHANGE_THRESHOLD,
    debounce_seconds: float = DEBOUNCE_SECONDS,
    facecam_mask: tuple[int, int, int, int] | None = None,
) -> list[DetectedKeyframe]:
    """Run tiled-delta scene detection over a video and extract full-res keyframes
    at each stable point after a change event settles.

    facecam_mask: optional (row_start, row_end, col_start, col_end) tile indices
    (0-7 each) to EXCLUDE from delta computation — use if the recording has a
    fixed-position facecam overlay that would otherwise trip the threshold
    continuously. Flagged in roadmap as something to test before trusting broadly.
    """
    out_path = Path(out_dir)
    orig_w, orig_h = _ffprobe_dimensions(video_path)
    scale_x = orig_w / SAMPLE_WIDTH
    scale_y = orig_h / SAMPLE_HEIGHT

    keyframes: list[DetectedKeyframe] = []
    prev_frame: np.ndarray | None = None
    active_event: ChangeEvent | None = None
    last_change_ts: float | None = None

    def _flush_event(snap_ts: float):
        """Snap a keyframe at snap_ts, using active_event's bounding box if present."""
        changed_region = None
        if active_event is not None:
            x, y, w, h = active_event.bounding_box()
            changed_region = (
                int(x * scale_x), int(y * scale_y),
                int(w * scale_x), int(h * scale_y),
            )
        kf_path = out_path / f"kf_{len(keyframes):04d}_{snap_ts:.2f}s.jpg"
        _extract_full_res_keyframe(video_path, snap_ts, kf_path)
        keyframes.append(DetectedKeyframe(timestamp=snap_ts, changed_region=changed_region))

    for ts, frame in _stream_low_res_frames(video_path):
        if prev_frame is None:
            prev_frame = frame
            # always snap an initial keyframe at t=0 (the starting UI state)
            _flush_event(ts)
            continue

        deltas = _tile_deltas(prev_frame, frame)

        if facecam_mask is not None:
            r0, r1, c0, c1 = facecam_mask
            deltas[r0:r1, c0:c1] = 0.0

        touched = np.argwhere(deltas > tile_threshold)  # (row, col) pairs

        if len(touched) > 0:
            if active_event is None:
                active_event = ChangeEvent(first_ts=ts, last_ts=ts)
            active_event.last_ts = ts
            for r, c in touched:
                active_event.tiles_touched.add((int(r), int(c)))
            last_change_ts = ts
        else:
            # frame is quiet — check if the debounce window has elapsed since
            # the last observed change
            if active_event is not None and last_change_ts is not None:
                if ts - last_change_ts >= debounce_seconds:
                    _flush_event(last_change_ts)
                    active_event = None
                    last_change_ts = None

        prev_frame = frame

    # flush any trailing event that never got a full debounce window
    # (e.g. change happened right before the video ends)
    if active_event is not None and last_change_ts is not None:
        _flush_event(last_change_ts)

    return keyframes


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python tiled_delta.py <video_path> <out_dir>")
        sys.exit(1)

    kfs = detect_keyframes(sys.argv[1], sys.argv[2])
    print(f"Detected {len(kfs)} keyframes:")
    for kf in kfs:
        print(f"  t={kf.timestamp:.2f}s  changed_region={kf.changed_region}")