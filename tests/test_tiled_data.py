"""
Tests for tiled_delta.py.

Generates small synthetic videos with ffmpeg (no checked-in fixture files)
to validate:
  1. Hard-cut detection lands on the correct transition timestamps.
  2. A debounce window correctly holds through sustained motion instead of
     firing keyframes mid-change.
  3. changed_region is a tight bounding box for a small localized change,
     not the full frame.
"""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "studio" / "ingest"))
from tiled_delta import detect_keyframes  # noqa: E402


@pytest.fixture
def tmp_video_dir(tmp_path):
    return tmp_path


def _make_color_sequence(out_path: Path, colors_hex: list[str], seg_duration: int = 3, size="640x360", fps=10):
    """Concatenate solid-color segments (via filter_complex, not stream-copy
    concat, to avoid timestamp artifacts) into a single test video."""
    inputs = []
    for c in colors_hex:
        inputs += ["-f", "lavfi", "-i", f"color=c={c}:s={size}:d={seg_duration}:r={fps}"]
    n = len(colors_hex)
    filter_inputs = "".join(f"[{i}:v]" for i in range(n))
    cmd = [
        "ffmpeg", "-y", *inputs,
        "-filter_complex", f"{filter_inputs}concat=n={n}:v=1:a=0[outv]",
        "-map", "[outv]", "-loglevel", "error", str(out_path),
    ]
    subprocess.run(cmd, check=True)


def test_hard_cut_detection(tmp_video_dir):
    video_path = tmp_video_dir / "hard_cuts.mp4"
    # Distinct-luma colors: white, black, red, blue -> transitions at t=3,6,9
    _make_color_sequence(video_path, ["0xFFFFFF", "0x000000", "0xFF0000", "0x0000FF"])

    keyframes = detect_keyframes(str(video_path), str(tmp_video_dir / "kf"))
    timestamps = [round(kf.timestamp) for kf in keyframes]

    assert timestamps == [0, 3, 6, 9], f"expected keyframes at [0, 3, 6, 9], got {timestamps}"


def test_debounce_holds_through_continuous_motion(tmp_video_dir):
    video_path = tmp_video_dir / "continuous_motion.mp4"
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "color=c=0x000000:s=640x360:d=3:r=10",
        "-f", "lavfi", "-i", "testsrc=size=640x360:rate=10:duration=4",
        "-f", "lavfi", "-i", "color=c=0xFFFFFF:s=640x360:d=3:r=10",
        "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[outv]",
        "-map", "[outv]", "-loglevel", "error", str(video_path),
    ]
    subprocess.run(cmd, check=True)

    keyframes = detect_keyframes(str(video_path), str(tmp_video_dir / "kf"))
    timestamps = [round(kf.timestamp) for kf in keyframes]

    # Should NOT fire a keyframe partway through the 3-7s motion window --
    # only the initial black frame and the settled point after motion ends.
    assert len(timestamps) == 2, (
        f"expected 2 keyframes (initial + post-motion settle), got {len(timestamps)}: {timestamps}"
    )
    assert timestamps[0] == 0
    assert 6 <= timestamps[1] <= 8, f"expected settle point near t=7, got {timestamps[1]}"


def test_changed_region_is_tight_for_localized_change(tmp_video_dir):
    video_path = tmp_video_dir / "small_region.mp4"
    # black background, small white box (100x60) appears at (500,280) at t=3
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "color=c=black:s=640x360:d=6:r=10",
        "-vf", "drawbox=x=500:y=280:w=100:h=60:color=white:t=fill:enable='gte(t,3)'",
        "-loglevel", "error", str(video_path),
    ]
    subprocess.run(cmd, check=True)

    keyframes = detect_keyframes(str(video_path), str(tmp_video_dir / "kf"))
    change_kf = next(kf for kf in keyframes if kf.changed_region is not None)

    x, y, w, h = change_kf.changed_region
    # Full frame is 640x360 -- the changed region should be well under half
    # the frame area, confirming it's localized rather than flagging everything.
    frame_area = 640 * 360
    region_area = w * h
    assert region_area < frame_area * 0.25, (
        f"changed_region {change_kf.changed_region} is too large relative to "
        f"the 640x360 frame -- expected a tight box around the (500,280,100,60) change"
    )
    # The detected box should contain the true box (allowing for tile-grid padding)
    assert x <= 500 and y <= 280 and (x + w) >= 600 and (y + h) >= 340