#!/usr/bin/env python3
"""A small, single-file video stabilizer GUI for Python 3.15.

Requirements:
    python -m pip install opencv-python numpy

Required for video export and accurate timing:
    Install FFmpeg with both ffmpeg and ffprobe on PATH.

On macOS the GUI uses native Aqua widgets and follows the system Light/Dark
appearance automatically; other platforms retain their existing colors. On
macOS, Tk named fonts are reduced modestly to prevent clipped text and controls.
Window sizing uses Tk logical display dimensions without forcing Retina scaling.

The application uses FFprobe to inspect source frame timing, OpenCV for video
decoding, motion analysis, trajectory smoothing, and per-frame stabilization,
and FFmpeg for all final video encoding. Constant-frame-rate clips stream
corrected BGR frames directly to FFmpeg using an exact rational frame rate.
Variable-frame-rate clips use a timestamped temporary PNG sequence and the
FFmpeg concat demuxer so individual presentation times are retained.
MP4/MOV output uses a 90 kHz video track timescale. FFmpeg muxes the original
audio against the measured duration of the encoded video, not frame_count/FPS.
Vulkan export retains the user's working av1_vulkan pattern: explicit device
initialization, format=nv12, and hwupload before AV1 encoding.

Encoding backends:
    * CPU software encoding (libx264, libx265, libsvtav1, FFV1, etc.)
    * Vulkan Video AV1 encoding (av1_vulkan), using the tested sequence:
      explicit Vulkan device initialization, NV12 conversion, hwupload, av1_vulkan.
      The app probes the actual raw-frame encode path and available speed levels.

Tracking modes:
    * KLT / Lucas-Kanade sparse optical flow
    * ORB binary-feature matching

The motion-analysis pass also writes compact, temporary grayscale thumbnails
with detected/tracked feature overlays, plus small source-color thumbnails for
the third-column tracking and output-framing previews. These are diagnostic-only
and are not used by the correction or encoding pipeline.

The black-border warning inverse-maps the exact output-canvas corners through
every frame's export transform and checks the selected X/Y shift against the
full source rectangle. It does not use an inscribed rectangular approximation.
The horizontal and vertical position sliders retain their full travel range;
positions that require border fill are warned about but remain exportable.
"""

from __future__ import annotations

import base64
import math
import os
import json
from fractions import Fraction
import re
import queue
import shutil
import sys
import subprocess
import tempfile
import threading
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox, ttk


# ---------------------------------------------------------------------------
# Bundled external tools (PyInstaller one-file / normal Python execution)
# ---------------------------------------------------------------------------

def configure_bundled_tools() -> dict[str, str | None]:
    """Prefer FFmpeg/FFprobe bundled in ``bin/``; otherwise use system PATH.

    PyInstaller's one-file bootloader extracts bundled binaries under
    ``sys._MEIPASS`` at launch. With the build command documented alongside
    this script, the expected locations are ``sys._MEIPASS/bin/ffmpeg`` and
    ``sys._MEIPASS/bin/ffprobe``. When running from source, a sibling ``bin/``
    directory is also supported.

    The function prepends that directory to this process's PATH so any child
    process that launches helper programs can find bundled dependencies.
    It returns explicit paths that the application uses for all FFmpeg and
    FFprobe invocations, avoiding accidental selection of another installation.
    Missing tools are not fatal at import time; the GUI can display a useful
    error and source-tree runs can fall back to tools installed on the system.
    """
    if getattr(sys, "frozen", False) and getattr(sys, "_MEIPASS", None):
        bundle_dir = Path(sys._MEIPASS)
    else:
        bundle_dir = Path(__file__).resolve().parent

    bundled_bin = bundle_dir / "bin"
    if bundled_bin.is_dir():
        bundled_bin_text = str(bundled_bin.resolve())
        existing_path = os.environ.get("PATH", "")
        path_entries = existing_path.split(os.pathsep) if existing_path else []
        if bundled_bin_text not in path_entries:
            os.environ["PATH"] = (
                bundled_bin_text + (os.pathsep + existing_path if existing_path else "")
            )

    resolved: dict[str, str | None] = {}
    for tool in ("ffmpeg", "ffprobe"):
        executable_names = (f"{tool}.exe", tool) if os.name == "nt" else (tool,)
        bundled_executable = next(
            (bundled_bin / name for name in executable_names
             if (bundled_bin / name).is_file()),
            None,
        )
        if bundled_executable is not None:
            resolved[tool] = str(bundled_executable.resolve())
        else:
            resolved[tool] = shutil.which(tool)

    return resolved


BUNDLED_TOOL_PATHS = configure_bundled_tools()


def find_external_tool(name: str) -> str | None:
    """Return a bundled executable first, then a system executable on PATH."""
    if name in BUNDLED_TOOL_PATHS:
        bundled_or_initial_path = BUNDLED_TOOL_PATHS[name]
        if bundled_or_initial_path and Path(bundled_or_initial_path).is_file():
            return bundled_or_initial_path
    return shutil.which(name)


APP_TITLE = "Simple Video Stabilizer"

CONTAINERS: dict[str, str] = {
    "MP4": ".mp4",
    "MKV": ".mkv",
    "AVI": ".avi",
    "MOV": ".mov",
}

# These are the format/codec combinations offered by the GUI. All actual
# video encoding is performed by FFmpeg; these labels are not OpenCV FourCCs.
VIDEO_CODECS: dict[str, dict[str, str]] = {
    "MP4": {
        "H.264 (avc1)": "avc1",
        "HEVC / H.265 (hvc1)": "hvc1",
        "AV1 (av1)": "av1",
        "MPEG-4 Part 2 (mp4v)": "mp4v",
    },
    "MKV": {
        "H.264 (avc1)": "avc1",
        "AV1 (av1)": "av1",
        "VP9 (VP90)": "VP90",
        "FFV1 lossless": "FFV1",
        "MPEG-4 Part 2 (mp4v)": "mp4v",
    },
    "AVI": {
        "MJPEG (MJPG)": "MJPG",
        "Xvid (XVID)": "XVID",
        "FFV1 lossless": "FFV1",
        "MPEG-4 Part 2 (FMP4)": "FMP4",
    },
    "MOV": {
        "H.264 (avc1)": "avc1",
        "HEVC / H.265 (hvc1)": "hvc1",
        "MPEG-4 Part 2 (mp4v)": "mp4v",
    },
}

AUDIO_CODECS: dict[str, dict[str, tuple[str, str]]] = {
    "MP4": {
        "AAC": ("aac", "192k"),
        "MP3": ("libmp3lame", "192k"),
    },
    "MKV": {
        "AAC": ("aac", "192k"),
        "MP3": ("libmp3lame", "192k"),
        "Opus": ("libopus", "160k"),
    },
    "AVI": {
        "MP3": ("libmp3lame", "192k"),
    },
    "MOV": {
        "AAC": ("aac", "192k"),
        "MP3": ("libmp3lame", "192k"),
    },
}


# FFmpeg CPU encoders used by the existing container/codec choices.
CPU_ENCODER_BY_CODEC: dict[str, str] = {
    "H.264 (avc1)": "libx264",
    "HEVC / H.265 (hvc1)": "libx265",
    "AV1 (av1)": "libsvtav1",
    "MPEG-4 Part 2 (mp4v)": "mpeg4",
    "MPEG-4 Part 2 (FMP4)": "mpeg4",
    "VP9 (VP90)": "libvpx-vp9",
    "FFV1 lossless": "ffv1",
    "MJPEG (MJPG)": "mjpeg",
    "Xvid (XVID)": "libxvid",
}

# The Vulkan path intentionally follows the user's known-working FFmpeg
# command: av1_vulkan with explicit Vulkan device initialization, NV12
# conversion, and hwupload. H.264/HEVC stay available through CPU encoders.
VULKAN_ENCODER_BY_CODEC: dict[str, str] = {
    "AV1 (av1)": "av1_vulkan",
}

SPEED_PRESETS: tuple[str, ...] = (
    "Fast",
    "Balanced",
    "Slow / better compression",
)

# Quality controls are configured dynamically for the selected backend/codec.
# CRF and QP are encoder-specific scales and should not be treated as equivalent.

# FFmpeg av1_vulkan exposes a driver-selected quality level. Higher values
# trade speed for quality. We probe each level on the actual device before
# making it selectable. Level 0 is the encoder default and matches the
# user's working command, which omits -quality entirely.
VULKAN_AV1_SPEED_LEVELS: dict[str, int] = {
    "Fast": 0,
    "Balanced": 1,
    "Slow / better compression": 2,
}


# CPU presets are encoder-specific. Vulkan AV1 uses its driver quality-level
# selector, which is tested separately for each speed choice. FFV1 remains
# mathematically lossless at every speed; its coder selection changes only
# compression effort and file size.
CPU_SPEED_VALUES: dict[str, dict[str, str | int]] = {
    "Fast": {"preset": "veryfast", "vp9_deadline": "realtime", "vp9_cpu_used": 8, "svtav1_preset": 12},
    "Balanced": {"preset": "medium", "vp9_deadline": "good", "vp9_cpu_used": 4, "svtav1_preset": 8},
    "Slow / better compression": {"preset": "slow", "vp9_deadline": "good", "vp9_cpu_used": 1, "svtav1_preset": 5},
}

FFV1_SPEED_VALUES: dict[str, dict[str, str | int]] = {
    "Fast": {"coder": "rice", "context": 0},
    "Balanced": {"coder": "range_def", "context": 1},
    "Slow / better compression": {"coder": "range_tab", "context": 1},
}

MPEG4_SPEED_VALUES: dict[str, str] = {
    "Fast": "zero",
    "Balanced": "epzs",
    "Slow / better compression": "xone",
}

XVID_SPEED_VALUES: dict[str, int] = {
    "Fast": 2,
    "Balanced": 4,
    "Slow / better compression": 6,
}

def quality_control_spec(backend: str, codec_name: str) -> dict[str, Any]:
    """Return the correct quality slider semantics for an encoder."""
    if backend == "Vulkan Video (GPU)":
        return {
            "label": "QP · AV1 Vulkan",
            "minimum": 0,
            "maximum": 255,
            "default": 24,
            "kind": "qp",
            "encoder": "av1_vulkan",
        }

    encoder = CPU_ENCODER_BY_CODEC.get(codec_name, "")
    if encoder == "ffv1":
        return {
            "label": "Lossless · no quality slider",
            "minimum": 0,
            "maximum": 0,
            "default": 0,
            "kind": "lossless",
            "encoder": encoder,
        }
    if encoder in ("libx264", "libx265"):
        return {
            "label": f"CRF · {encoder}",
            "minimum": 0,
            "maximum": 51,
            "default": 18 if encoder == "libx264" else 20,
            "kind": "crf",
            "encoder": encoder,
        }
    if encoder in ("libsvtav1", "libvpx-vp9"):
        return {
            "label": f"CRF · {encoder}",
            "minimum": 0,
            "maximum": 63,
            "default": 24 if encoder == "libsvtav1" else 30,
            "kind": "crf",
            "encoder": encoder,
        }
    if encoder == "mjpeg":
        return {
            "label": "QScale · MJPEG",
            "minimum": 2,
            "maximum": 31,
            "default": 3,
            "kind": "qscale",
            "encoder": encoder,
        }
    if encoder in ("mpeg4", "libxvid"):
        return {
            "label": f"QScale · {encoder}",
            "minimum": 1,
            "maximum": 31,
            "default": 4,
            "kind": "qscale",
            "encoder": encoder,
        }
    return {
        "label": "Quality",
        "minimum": 1,
        "maximum": 31,
        "default": 4,
        "kind": "qscale",
        "encoder": encoder,
    }


def quality_assessment(kind: str, value: int, encoder: str) -> str:
    """Human-readable approximate quality/compression tradeoff."""
    if kind == "lossless":
        return "FFV1 is mathematically lossless. Speed changes compression effort, not image quality."
    if kind == "qp":
        if value <= 32:
            rating = "Very high quality range; expect large files."
        elif value <= 64:
            rating = "High quality; fine detail should be well retained."
        elif value <= 100:
            rating = "Balanced-to-good quality; a useful range to test for everyday footage."
        elif value <= 150:
            rating = "Strong compression; fine textures and motion detail may soften."
        elif value <= 200:
            rating = "Very strong compression; visible artifacts are increasingly likely."
        else:
            rating = "Extremely aggressive compression; substantial detail loss is likely."
        return f"Lower QP = better quality and larger files. QP {value}: {rating} Quality is driver/content-dependent; check a sample export."
    if kind == "crf":
        if encoder in ("libx264", "libx265"):
            if value == 0:
                rating = "Encoder-level lossless mode; conversion to the encoder pixel format can still change samples."
            elif value <= 15:
                rating = "Visually near-transparent for many clips; very large files."
            elif value <= 18:
                rating = "Very high quality; usually preserves fine detail well."
            elif value <= 23:
                rating = "High-to-good quality; a practical everyday range."
            elif value <= 28:
                rating = "Moderate quality; smaller files, with texture loss increasingly visible."
            else:
                rating = "Strong compression; visible artifacts are increasingly likely."
        else:
            if value <= 18:
                rating = "Very high quality; typically large files."
            elif value <= 28:
                rating = "High-to-good quality; useful everyday range."
            elif value <= 38:
                rating = "Moderate compression; some fine-detail loss is likely."
            elif value <= 48:
                rating = "Strong compression; visible artifacts are increasingly likely."
            else:
                rating = "Very aggressive compression; substantial detail loss is likely."
        return f"Lower CRF = better quality and larger files. CRF {value}: {rating}"
    # qscale: lower values mean better quality.
    if value <= 3:
        rating = "Very high quality; larger files."
    elif value <= 6:
        rating = "High quality; good starting range."
    elif value <= 10:
        rating = "Moderate quality; smaller files with visible softening possible."
    elif value <= 18:
        rating = "Strong compression; artifacts become more apparent."
    else:
        rating = "Very aggressive compression; substantial quality loss likely."
    return f"Lower qscale = better quality and larger files. Value {value}: {rating}"


def _ffmpeg_encoder_listing(ffmpeg_path: str) -> str:
    """Return FFmpeg's encoder listing (stdout and stderr)."""
    try:
        completed = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=12,
            check=False,
        )
        return (completed.stdout or "") + "\n" + (completed.stderr or "")
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _parse_ffmpeg_encoder_names(listing: str) -> set[str]:
    """Return video encoder names from ``ffmpeg -encoders`` output."""
    names: set[str] = set()
    for line in listing.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("V"):
            names.add(parts[1])
    return names


def _parse_ffmpeg_audio_encoder_names(listing: str) -> set[str]:
    """Return audio encoder names from ``ffmpeg -encoders`` output."""
    names: set[str] = set()
    for line in listing.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("A"):
            names.add(parts[1])
    return names


def _fraction_or_none(value: Any) -> Fraction | None:
    """Parse an FFprobe rational or decimal string without float-rounding it."""
    if value in (None, "", "N/A", "0/0"):
        return None
    try:
        result = Fraction(str(value))
        return result if result > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def probe_video_stream_summary(input_path: str) -> dict[str, Any]:
    """Quick stream-only probe for the file-loaded UI (does not scan every frame)."""
    ffprobe_path = find_external_tool("ffprobe")
    if not ffprobe_path:
        raise RuntimeError("FFprobe was not found on PATH. Install FFmpeg with ffprobe.")
    command = [
        ffprobe_path, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
        "-of", "json", input_path,
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    if completed.returncode != 0:
        raise RuntimeError("FFprobe could not inspect the video stream: " + completed.stderr.strip())
    data = json.loads(completed.stdout)
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError("FFprobe did not find a video stream.")
    return streams[0]


def _ffprobe_timing_payload(input_path: str, *, show_frames: bool) -> dict[str, Any]:
    """Run a timing-only FFprobe query.

    The fast path enumerates compressed video packets and does not decode image
    frames. The fallback enumerates decoded frames only when packet PTS cannot
    be mapped one-to-one to the stream's declared frame count.
    """
    ffprobe_path = find_external_tool("ffprobe")
    if not ffprobe_path:
        raise RuntimeError(
            "FFprobe was not found on PATH. Install FFmpeg with ffprobe; the app "
            "needs source presentation timestamps to export reliably."
        )

    if show_frames:
        item_name = "frame"
        item_fields = (
            "best_effort_timestamp,pkt_duration,"
            "best_effort_timestamp_time,pkt_duration_time"
        )
        item_option = "-show_frames"
    else:
        item_name = "packet"
        item_fields = "pts,duration,pts_time,duration_time"
        item_option = "-show_packets"

    command = [
        ffprobe_path,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_streams",
        item_option,
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,time_base,start_time,duration,nb_frames:"
        f"{item_name}={item_fields}",
        "-of", "json",
        input_path,
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=120, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("FFprobe timed out while reading source presentation timestamps.") from exc
    except OSError as exc:
        raise RuntimeError(f"Could not start FFprobe: {exc}") from exc

    if completed.returncode != 0:
        raise RuntimeError("FFprobe could not inspect source timing: " + completed.stderr.strip())
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("FFprobe returned invalid JSON while inspecting source timing.") from exc


def _parse_timing_records(
    payload: dict[str, Any], *, from_frames: bool
) -> tuple[dict[str, Any], list[Fraction], list[Fraction | None]]:
    """Parse timestamps in presentation order, retaining rational precision."""
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError("FFprobe did not find a readable video stream.")
    stream = streams[0]
    stream_time_base = _fraction_or_none(stream.get("time_base"))
    items = payload.get("frames" if from_frames else "packets") or []
    records: list[tuple[Fraction, Fraction | None]] = []

    ts_key = "best_effort_timestamp" if from_frames else "pts"
    ts_time_key = "best_effort_timestamp_time" if from_frames else "pts_time"
    duration_key = "pkt_duration" if from_frames else "duration"
    duration_time_key = "pkt_duration_time" if from_frames else "duration_time"

    for item in items:
        timestamp: Fraction | None = None
        raw_ticks = item.get(ts_key)
        if stream_time_base is not None and raw_ticks not in (None, "", "N/A"):
            try:
                timestamp = Fraction(int(raw_ticks), 1) * stream_time_base
            except (ValueError, ZeroDivisionError):
                timestamp = None
        if timestamp is None:
            raw_ts = item.get(ts_time_key)
            try:
                timestamp = Fraction(str(raw_ts)) if raw_ts not in (None, "", "N/A") else None
            except (ValueError, ZeroDivisionError):
                timestamp = None
        if timestamp is None:
            continue

        duration: Fraction | None = None
        raw_duration_ticks = item.get(duration_key)
        if stream_time_base is not None and raw_duration_ticks not in (None, "", "N/A"):
            try:
                candidate = Fraction(int(raw_duration_ticks), 1) * stream_time_base
                duration = candidate if candidate > 0 else None
            except (ValueError, ZeroDivisionError):
                duration = None
        if duration is None:
            raw_duration = item.get(duration_time_key)
            try:
                duration = Fraction(str(raw_duration)) if raw_duration not in (None, "", "N/A") else None
            except (ValueError, ZeroDivisionError):
                duration = None
        records.append((timestamp, duration if duration and duration > 0 else None))

    # ffprobe packet enumeration follows decode order for codecs with B-frames.
    # OpenCV VideoCapture returns presentation order, so sort by PTS before
    # pairing timestamps with decoded frames.
    records.sort(key=lambda record: record[0])
    timestamps = [record[0] for record in records]
    durations = [record[1] for record in records]
    if len(timestamps) < 2:
        raise RuntimeError("FFprobe found fewer than two timestamped video frames/packets.")
    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise RuntimeError("Source contains duplicate or non-monotonic presentation timestamps.")
    return stream, timestamps, durations


def probe_video_timing(input_path: str) -> dict[str, Any]:
    """Read source timing quickly, without decoding all frames in normal cases.

    First use FFprobe's packet listing. This reads compressed packet metadata
    and is substantially cheaper than -show_frames, which forces a full decode
    before OpenCV starts its own motion-analysis decode. For normal MP4/MOV
    files with one video packet per frame, packet PTS sorted into presentation
    order maps directly to OpenCV's decoded frame order. Fall back to
    -show_frames only if packet count/timestamps are not safely mappable.
    """
    payload = _ffprobe_timing_payload(input_path, show_frames=False)
    try:
        stream, raw_timestamps, packet_durations = _parse_timing_records(
            payload, from_frames=False
        )
        declared_count = stream.get("nb_frames")
        if declared_count not in (None, "", "N/A"):
            try:
                expected_count = int(declared_count)
            except (TypeError, ValueError):
                expected_count = 0
            if expected_count > 0 and len(raw_timestamps) != expected_count:
                raise RuntimeError(
                    f"FFprobe packet count ({len(raw_timestamps)}) does not match "
                    f"the stream frame count ({expected_count}); using decoded-frame timing fallback."
                )
        timing_method = "compressed packet timestamps (no video-frame decode)"
    except RuntimeError as packet_error:
        # Some containers/codecs do not expose one packet per displayed frame,
        # or omit usable packet PTS. Retain the original correctness fallback.
        payload = _ffprobe_timing_payload(input_path, show_frames=True)
        stream, raw_timestamps, packet_durations = _parse_timing_records(
            payload, from_frames=True
        )
        timing_method = "decoded-frame timestamps (compatibility fallback)"

    stream_time_base = _fraction_or_none(stream.get("time_base"))
    deltas = [b - a for a, b in zip(raw_timestamps, raw_timestamps[1:])]
    if any(delta <= 0 for delta in deltas):
        raise RuntimeError(
            "The source contains duplicate or non-monotonic video presentation timestamps. "
            "The app cannot safely map those timestamps to OpenCV's decoded frame order."
        )

    sorted_deltas = sorted(deltas)
    median_delta = sorted_deltas[len(sorted_deltas) // 2]
    strict_tolerance = max(Fraction(2, 1_000_000), median_delta / 10_000)

    r_rate = _fraction_or_none(stream.get("r_frame_rate"))
    avg_rate = _fraction_or_none(stream.get("avg_frame_rate"))
    frame_rate: Fraction | None = None
    # Trust nominal r_frame_rate only when it agrees with every observed PTS
    # delta (within one source time-base tick). Do not blindly trust avg_rate;
    # some MOV files report a misleading average despite regular frame cadence.
    quantization_tolerance = max(
        strict_tolerance,
        (stream_time_base + Fraction(1, 1_000_000_000)) if stream_time_base else strict_tolerance,
    )
    for candidate in (r_rate, avg_rate):
        if candidate:
            expected_delta = Fraction(1, 1) / candidate
            if all(abs(delta - expected_delta) <= quantization_tolerance for delta in deltas):
                frame_rate = candidate
                break

    is_cfr = frame_rate is not None or all(
        abs(delta - median_delta) <= strict_tolerance for delta in deltas
    )
    if is_cfr:
        if frame_rate is None:
            for candidate in (r_rate, avg_rate):
                if candidate and abs(Fraction(1, 1) / candidate - median_delta) <= strict_tolerance:
                    frame_rate = candidate
                    break
        if frame_rate is None:
            frame_rate = (Fraction(1, 1) / median_delta).limit_denominator(1_000_000)
        frame_durations = deltas + [deltas[-1]]
    else:
        frame_durations = list(deltas)
        last_duration = packet_durations[-1] if packet_durations else None
        if last_duration is None:
            last_duration = median_delta
        frame_durations.append(last_duration)
        total_duration = (raw_timestamps[-1] - raw_timestamps[0]) + last_duration
        frame_rate = Fraction(len(raw_timestamps), 1) / total_duration

    relative_timestamps = [value - raw_timestamps[0] for value in raw_timestamps]
    total_duration = relative_timestamps[-1] + frame_durations[-1]
    return {
        "frame_count": len(raw_timestamps),
        "fps": float(frame_rate),
        "fps_rational": f"{frame_rate.numerator}/{frame_rate.denominator}",
        "is_cfr": bool(is_cfr),
        "timestamps": [float(value) for value in relative_timestamps],
        "frame_durations": [float(value) for value in frame_durations],
        "duration": float(total_duration),
        "source_time_base": stream.get("time_base", "unknown"),
        "source_r_frame_rate": stream.get("r_frame_rate", "unknown"),
        "source_avg_frame_rate": stream.get("avg_frame_rate", "unknown"),
        "timing_probe_method": timing_method,
    }

def _ffconcat_quote(path: str) -> str:
    """Quote a path for an ffconcat manifest."""
    normalized = Path(path).resolve().as_posix()
    return "'" + normalized.replace("\\", "\\\\").replace("'", "\\'") + "'"


def write_ffconcat_manifest(frame_paths: list[str], frame_durations: list[float], manifest_path: str) -> None:
    """Write a high-timebase concat manifest with exact per-frame durations.

    Each still-image demuxer is assigned a 90 kHz time base. The final image is
    listed twice: the second entry establishes the end timestamp of the final
    real frame. Export uses -frames:v N and -t to omit that sentinel duplicate.
    """
    if not frame_paths or len(frame_paths) != len(frame_durations):
        raise ValueError("Frame paths and frame durations must have the same non-zero length.")
    lines = ["ffconcat version 1.0"]
    for path, duration in zip(frame_paths, frame_durations):
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Invalid frame duration in source timing: {duration!r}")
        lines.extend([
            f"file {_ffconcat_quote(path)}",
            "option framerate 90000",
            f"duration {duration:.12f}",
        ])
    lines.extend([
        f"file {_ffconcat_quote(frame_paths[-1])}",
        "option framerate 90000",
    ])
    Path(manifest_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _probe_encoded_video_timing(video_path: str) -> dict[str, Any]:
    """Probe an encoded intermediate and calculate its timeline from frames.

    Avoid relying only on container stream.duration: with reordered codecs it
    can differ from the presentation end. We calculate end = last PTS + last
    frame duration from decoded frame timing.
    """
    timing = probe_video_timing(video_path)
    return timing


def _vulkan_device_candidates() -> list[tuple[int, str]]:
    """Return Vulkan physical-device indices, preferring an AMD Radeon device.

    FFmpeg and vulkaninfo normally enumerate Vulkan physical devices in the
    same loader order. If vulkaninfo is unavailable, device 0 is tested.
    """
    vulkaninfo = shutil.which("vulkaninfo")
    if not vulkaninfo:
        return [(0, "Vulkan device 0 (name unavailable; install vulkan-tools for device names)")]
    try:
        completed = subprocess.run(
            [vulkaninfo, "--summary"],
            capture_output=True,
            text=True,
            timeout=12,
            check=False,
        )
        summary = (completed.stdout or "") + "\n" + (completed.stderr or "")
    except (OSError, subprocess.TimeoutExpired):
        return [(0, "Vulkan device 0 (vulkaninfo query failed)")]

    devices: list[tuple[int, str]] = []
    # Typical vulkaninfo summary blocks look like GPU0:\n deviceName = ...
    matches = list(re.finditer(r"(?m)^GPU(\d+):\s*$", summary))
    for index, match in enumerate(matches):
        block_end = matches[index + 1].start() if index + 1 < len(matches) else len(summary)
        block = summary[match.end():block_end]
        name_match = re.search(r"(?m)^\s*deviceName\s*=\s*(.+?)\s*$", block)
        vendor_match = re.search(r"(?m)^\s*vendorID\s*=\s*(0x[0-9a-fA-F]+|\d+)\s*$", block)
        name = name_match.group(1).strip() if name_match else f"Vulkan device {match.group(1)}"
        vendor = vendor_match.group(1).lower() if vendor_match else ""
        if vendor == "0x1002" or "amd" in name.lower() or "radeon" in name.lower():
            name = name + " (AMD preferred)"
        devices.append((int(match.group(1)), name))

    if not devices:
        return [(0, "Vulkan device 0 (vulkaninfo returned no GPU blocks)")]
    devices.sort(key=lambda item: ("amd preferred" not in item[1].lower(), item[0]))
    return devices


def _radv_environment_attempts() -> list[tuple[str, dict[str, str]]]:
    """Environment variants for Mesa RADV where video encode is gated."""
    attempts: list[tuple[str, dict[str, str]]] = [("current environment", {})]
    if os.name != "posix":
        return attempts

    for variable in ("RADV_PERFTEST", "RADV_EXPERIMENTAL"):
        current = os.environ.get(variable, "")
        values = [part.strip() for part in current.split(",") if part.strip()]
        for value in ("video_decode", "video_encode"):
            if value not in values:
                values.append(value)
        attempts.append((f"{variable}=video_decode,video_encode", {variable: ",".join(values)}))
    return attempts


def _run_vulkan_encoder_test(
    ffmpeg_path: str,
    encoder_name: str,
    device_index: int,
    env_overrides: dict[str, str],
    speed_preset: str,
    timeout: int = 12,
) -> tuple[bool, str]:
    """Test the same raw-frame -> NV12 -> hwupload -> Vulkan AV1 path as export.

    The two test frames are generated in memory as BGR24, just like the frames
    supplied by OpenCV during an actual export. This checks more than GPU
    visibility: it checks device creation, filter-device association, pixel
    conversion, hardware upload, the chosen encoder, and the requested speed
    level.
    """
    frame_width = 128
    frame_height = 128
    frame_count = 2
    test_frame = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
    test_frame[16:112, 16:112] = (40, 120, 220)
    raw_input = test_frame.tobytes() * frame_count

    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel", "verbose",
        "-y",
        "-init_hw_device", f"vulkan=vk:{device_index}",
        "-filter_hw_device", "vk",
        "-f", "rawvideo",
        "-pixel_format", "bgr24",
        "-video_size", f"{frame_width}x{frame_height}",
        "-framerate", "1",
        "-i", "pipe:0",
        "-frames:v", str(frame_count),
        "-an",
        "-vf", "format=nv12,hwupload",
        "-c:v", encoder_name,
        "-qp", "24",
    ]
    speed_level = VULKAN_AV1_SPEED_LEVELS[speed_preset]
    if speed_level != 0:
        command.extend(["-quality", str(speed_level)])
    command.extend(["-f", "null", "-"])

    environment = os.environ.copy()
    environment.update(env_overrides)
    try:
        completed = subprocess.run(
            command,
            input=raw_input,
            capture_output=True,
            text=False,
            timeout=timeout,
            check=False,
            env=environment,
        )
    except subprocess.TimeoutExpired:
        return False, f"{encoder_name} ({speed_preset}): Vulkan test timed out after {timeout} seconds."
    except OSError as exc:
        return False, f"{encoder_name}: could not launch FFmpeg: {exc}"

    log_text = (
        (completed.stderr or b"").decode("utf-8", errors="replace")
        + "\n"
        + (completed.stdout or b"").decode("utf-8", errors="replace")
    ).strip()
    return completed.returncode == 0, log_text


def detect_vulkan_video_encoders() -> dict[str, Any]:
    """Test FFmpeg's AV1 Vulkan encoder using the user's known-working pipeline.

    The app specifically tests av1_vulkan because that is the encoder in the
    user's confirmed-working command. Other Vulkan codec names are not treated
    as equivalent or assumed to work merely because FFmpeg lists them.
    """
    ffmpeg_path = find_external_tool("ffmpeg")
    result: dict[str, Any] = {
        "ffmpeg": ffmpeg_path,
        "encoders": {},
        "status": "",
        "details": [],
    }
    if not ffmpeg_path:
        result["status"] = "FFmpeg not found. Install FFmpeg and put it on PATH."
        return result

    listing = _ffmpeg_encoder_listing(ffmpeg_path)
    encoder_names = _parse_ffmpeg_encoder_names(listing)
    encoder_name = "av1_vulkan"
    if encoder_name not in encoder_names:
        result["status"] = (
            "This FFmpeg build does not include av1_vulkan. Vulkan GPU visibility "
            "alone is insufficient; install an FFmpeg build with AV1 Vulkan Video encoding. "
            "CPU encoding remains available."
        )
        result["details"] = ["Missing encoder: av1_vulkan (checked with ffmpeg -encoders)."]
        return result

    candidates = _vulkan_device_candidates()
    env_attempts = _radv_environment_attempts()
    failures: list[str] = []

    for device_index, device_name in candidates:
        for env_label, env_overrides in env_attempts:
            supported_speed_presets: list[str] = []
            last_success_log = ""
            for speed_index, speed_preset in enumerate(SPEED_PRESETS):
                ok, log_text = _run_vulkan_encoder_test(
                    ffmpeg_path,
                    encoder_name,
                    device_index,
                    env_overrides,
                    speed_preset,
                    timeout=12,
                )
                if ok:
                    supported_speed_presets.append(speed_preset)
                    last_success_log = log_text
                else:
                    tail = "\n".join(log_text.splitlines()[-8:])
                    failures.append(
                        f"{encoder_name} on device {device_index} ({env_label}, "
                        f"{speed_preset}) failed: "
                        + (tail or "FFmpeg returned a non-zero status.")
                    )
                    # Fast is the tested command's default quality level
                    # (no -quality option). If it fails, this environment
                    # cannot use the same base path; try the next RADV env.
                    if speed_index == 0:
                        break
            if "Fast" in supported_speed_presets:
                runtime_name = None
                for pattern in (
                    r"(?im)^.*(?:deviceName|Device name|Selected device|Using device)\s*[:=]\s*(.+)$",
                    r"(?im)^.*Vulkan device\s*\d*\s*[:=]\s*(.+)$",
                ):
                    found = re.search(pattern, last_success_log)
                    if found:
                        runtime_name = found.group(1).strip()
                        break
                result["encoders"][encoder_name] = {
                    "encoder": encoder_name,
                    "device_index": device_index,
                    "device_name": runtime_name or device_name,
                    "env_overrides": dict(env_overrides),
                    "environment_mode": env_label,
                    "supported_speed_presets": supported_speed_presets,
                }
                result["status"] = (
                    f"Vulkan AV1 ready: {encoder_name} · "
                    f"{runtime_name or device_name} · tested speed modes: "
                    f"{', '.join(supported_speed_presets)}"
                )
                result["details"] = failures
                return result

    result["status"] = (
        "No usable AV1 Vulkan encoder passed the raw-frame → NV12 → hwupload test. "
        "CPU encoding remains available."
    )
    result["details"] = failures
    return result

def _ffmpeg_output_tag(codec_name: str, container_name: str) -> list[str]:
    if container_name in ("MP4", "MOV"):
        if codec_name == "H.264 (avc1)":
            return ["-tag:v", "avc1"]
        if codec_name == "HEVC / H.265 (hvc1)":
            return ["-tag:v", "hvc1"]
    return []


def build_ffmpeg_video_command(
    settings: dict[str, Any],
    output_path: str,
    vulkan_encoder_info: dict[str, Any] | None = None,
    frame_manifest_path: str | None = None,
) -> list[str]:
    """Build FFmpeg command for either CFR rawvideo or timestamped VFR frames."""
    ffmpeg_path = find_external_tool("ffmpeg")
    if not ffmpeg_path:
        raise RuntimeError("FFmpeg was not found on PATH. It is required for every video export.")

    width = int(settings["width"])
    height = int(settings["height"])
    fps_rational = str(settings.get("fps_rational") or settings.get("timing", {}).get("fps_rational") or "30/1")
    codec_name = settings["codec_name"]
    quality_value = int(settings["quality_value"])
    speed_name = settings["speed_preset"]
    backend = settings["encoding_backend"]
    use_concat = frame_manifest_path is not None

    command = [ffmpeg_path, "-hide_banner", "-loglevel", "warning", "-y"]

    if backend == "Vulkan Video (GPU)":
        if codec_name not in VULKAN_ENCODER_BY_CODEC:
            raise ValueError(
                "The tested Vulkan path uses AV1 (av1_vulkan). Select AV1 in an MP4/MKV "
                "container, or switch to CPU encoding for H.264, HEVC, VP9, and other codecs."
            )
        if settings["container"] not in ("MP4", "MKV"):
            raise ValueError("AV1 Vulkan output is configured for MP4 or MKV containers.")
        if not vulkan_encoder_info:
            raise RuntimeError(
                "AV1 Vulkan has not passed the real raw-frame → NV12 → hwupload test. "
                "Use Test Vulkan or select CPU encoding."
            )

        encoder_name = VULKAN_ENCODER_BY_CODEC[codec_name]
        device_index = int(vulkan_encoder_info["device_index"])
        speed_level = VULKAN_AV1_SPEED_LEVELS[speed_name]
        frame_filter = "format=nv12,hwupload"
        if width % 2 or height % 2:
            frame_filter = "crop=trunc(iw/2)*2:trunc(ih/2)*2,format=nv12,hwupload"
        command.extend([
            "-init_hw_device", f"vulkan=vk:{device_index}",
            "-filter_hw_device", "vk",
        ])
        if use_concat:
            command.extend(["-f", "concat", "-safe", "0", "-i", frame_manifest_path])
        else:
            command.extend([
                "-f", "rawvideo",
                "-pixel_format", "bgr24",
                "-video_size", f"{width}x{height}",
                "-framerate", fps_rational,
                "-i", "pipe:0",
            ])
        command.extend([
            "-an",
            "-vf", frame_filter,
            "-c:v", encoder_name,
            "-qp", str(quality_value),
        ])
        if speed_level != 0:
            supported = vulkan_encoder_info.get("supported_speed_presets", [])
            if speed_name not in supported:
                raise RuntimeError(
                    f"The Vulkan device did not pass its {speed_name!r} speed-level test. "
                    f"Supported modes: {', '.join(supported) or 'none'}."
                )
            command.extend(["-quality", str(speed_level)])
    else:
        encoder_name = CPU_ENCODER_BY_CODEC.get(codec_name)
        if not encoder_name:
            raise ValueError(f"No FFmpeg CPU encoder mapping exists for {codec_name}.")

        if use_concat:
            command.extend(["-f", "concat", "-safe", "0", "-i", frame_manifest_path])
        else:
            command.extend([
                "-f", "rawvideo",
                "-pixel_format", "bgr24",
                "-video_size", f"{width}x{height}",
                "-framerate", fps_rational,
                "-i", "pipe:0",
            ])
        command.extend(["-an", "-c:v", encoder_name])

        speed = CPU_SPEED_VALUES[speed_name]
        if encoder_name == "libx264":
            command.extend(["-preset", str(speed["preset"]), "-crf", str(quality_value), "-pix_fmt", "yuv420p"])
        elif encoder_name == "libx265":
            command.extend(["-preset", str(speed["preset"]), "-crf", str(quality_value), "-pix_fmt", "yuv420p"])
        elif encoder_name == "libvpx-vp9":
            command.extend([
                "-crf", str(quality_value), "-b:v", "0",
                "-deadline", str(speed["vp9_deadline"]),
                "-cpu-used", str(speed["vp9_cpu_used"]),
                "-pix_fmt", "yuv420p",
            ])
        elif encoder_name == "libsvtav1":
            command.extend([
                "-preset", str(speed["svtav1_preset"]),
                "-crf", str(quality_value), "-pix_fmt", "yuv420p",
            ])
        elif encoder_name == "ffv1":
            ffv1_speed = FFV1_SPEED_VALUES[speed_name]
            command.extend([
                "-level", "3", "-coder", str(ffv1_speed["coder"]),
                "-context", str(ffv1_speed["context"]),
                "-slicecrc", "1", "-pix_fmt", "bgr0",
            ])
        elif encoder_name in ("mpeg4", "libxvid"):
            q_option = "-q:v" if encoder_name == "mpeg4" else "-qscale:v"
            command.extend([q_option, str(quality_value), "-pix_fmt", "yuv420p"])
            if encoder_name == "mpeg4":
                command.extend(["-motion_est", MPEG4_SPEED_VALUES[speed_name]])
            else:
                command.extend(["-me_quality", str(XVID_SPEED_VALUES[speed_name])])
        elif encoder_name == "mjpeg":
            command.extend(["-q:v", str(quality_value), "-pix_fmt", "yuvj420p"])

        if encoder_name != "ffv1":
            command.extend(["-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2"])

    # Explicit output timestamp handling. CFR input has exact rational timing;
    # concat input carries individual VFR timestamps and must pass them through.
    # Pass the timestamps received from the input untouched. For rawvideo the
    # exact -framerate rational already creates a constant cadence; for concat
    # input each image has an explicit PTS. Forcing an encoder time base here
    # can make FFmpeg's CFR synchronizer duplicate thousands of frames.
    command.extend(["-fps_mode:v", "passthrough"])
    if use_concat:
        command.extend(["-frames:v", str(settings["timing"]["frame_count"])])
        command.extend(["-t", f"{float(settings['timing']['duration']):.12f}"])
    if settings["container"] in ("MP4", "MOV"):
        command.extend(["-video_track_timescale", "90000", "-movflags", "+faststart"])
    command.extend(_ffmpeg_output_tag(codec_name, settings["container"]))
    command.append(output_path)
    return command


# ---------------------------------------------------------------------------
# Motion estimation and stabilization math
# ---------------------------------------------------------------------------


def _estimate_affine_klt(
    previous_gray: np.ndarray,
    current_gray: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Estimate KLT motion and return the exact feature tracks for preview."""
    empty = np.empty((0, 2), dtype=np.float32)
    points_previous = cv2.goodFeaturesToTrack(
        previous_gray,
        maxCorners=1800,
        qualityLevel=0.01,
        minDistance=8,
        blockSize=7,
        useHarrisDetector=False,
    )
    if points_previous is None:
        return None, empty, empty, empty, empty, None

    detected_previous = points_previous.reshape(-1, 2).astype(np.float32, copy=False)
    points_current, status, _errors = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        points_previous,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if points_current is None or status is None:
        return None, empty, empty, detected_previous, empty, None

    good_mask = status.ravel() == 1
    good_previous = points_previous[good_mask].reshape(-1, 2).astype(np.float32, copy=False)
    good_current = points_current[good_mask].reshape(-1, 2).astype(np.float32, copy=False)
    if len(good_previous) < 8:
        return None, good_previous, good_current, detected_previous, good_current, None

    affine, inliers = cv2.estimateAffinePartial2D(
        good_previous,
        good_current,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=2000,
        confidence=0.99,
        refineIters=10,
    )
    inlier_mask = inliers.ravel().astype(bool) if inliers is not None else None
    return (
        affine,
        good_previous,
        good_current,
        detected_previous,
        good_current,
        inlier_mask,
    )


def _estimate_affine_orb(
    previous_gray: np.ndarray,
    current_gray: np.ndarray,
    orb: cv2.ORB,
    matcher: cv2.BFMatcher,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Estimate ORB motion and return detected/matched points for preview."""
    empty = np.empty((0, 2), dtype=np.float32)
    keypoints_a, descriptors_a = orb.detectAndCompute(previous_gray, None)
    keypoints_b, descriptors_b = orb.detectAndCompute(current_gray, None)
    detected_a = np.float32([kp.pt for kp in keypoints_a]) if keypoints_a else empty
    detected_b = np.float32([kp.pt for kp in keypoints_b]) if keypoints_b else empty

    if descriptors_a is None or descriptors_b is None:
        return None, empty, empty, detected_a, detected_b, None
    if len(keypoints_a) < 8 or len(keypoints_b) < 8:
        return None, empty, empty, detected_a, detected_b, None

    try:
        pairs = matcher.knnMatch(descriptors_a, descriptors_b, k=2)
    except cv2.error:
        return None, empty, empty, detected_a, detected_b, None

    good_matches = [
        first
        for pair in pairs
        if len(pair) == 2
        for first, second in [pair]
        if first.distance < 0.75 * second.distance
    ]
    if len(good_matches) < 8:
        if good_matches:
            source_points = np.float32([keypoints_a[m.queryIdx].pt for m in good_matches])
            destination_points = np.float32([keypoints_b[m.trainIdx].pt for m in good_matches])
        else:
            source_points, destination_points = empty, empty
        return None, source_points, destination_points, detected_a, detected_b, None

    source_points = np.float32(
        [keypoints_a[match.queryIdx].pt for match in good_matches]
    )
    destination_points = np.float32(
        [keypoints_b[match.trainIdx].pt for match in good_matches]
    )

    affine, inliers = cv2.estimateAffinePartial2D(
        source_points,
        destination_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=2000,
        confidence=0.99,
        refineIters=10,
    )
    inlier_mask = inliers.ravel().astype(bool) if inliers is not None else None
    return affine, source_points, destination_points, detected_a, detected_b, inlier_mask


def _write_motion_preview_frame(
    preview_dir: Path,
    frame_index: int,
    gray: np.ndarray,
    detected_points: np.ndarray,
    source_track_points: np.ndarray,
    target_track_points: np.ndarray,
    inlier_mask: np.ndarray | None,
    preview_size: tuple[int, int],
) -> dict[str, int]:
    """Write a compact grayscale thumbnail with detector/tracker overlays."""
    preview_gray = cv2.resize(gray, preview_size, interpolation=cv2.INTER_AREA)
    canvas = cv2.cvtColor(preview_gray, cv2.COLOR_GRAY2BGR)
    scale_x = preview_size[0] / float(gray.shape[1])
    scale_y = preview_size[1] / float(gray.shape[0])

    detected = np.asarray(detected_points, dtype=np.float32).reshape(-1, 2)
    source_tracks = np.asarray(source_track_points, dtype=np.float32).reshape(-1, 2)
    target_tracks = np.asarray(target_track_points, dtype=np.float32).reshape(-1, 2)

    # Orange dots indicate detector/keypoint responses on this grayscale frame.
    for point in detected:
        x, y = int(round(point[0] * scale_x)), int(round(point[1] * scale_y))
        if 0 <= x < preview_size[0] and 0 <= y < preview_size[1]:
            cv2.circle(canvas, (x, y), 2, (0, 165, 255), -1, cv2.LINE_AA)

    # Lines show source->current correspondence. RANSAC inliers are green;
    # rejected correspondences are red. Without a model, candidates are amber.
    inlier_count = 0
    outlier_count = 0
    tracked_count = min(len(source_tracks), len(target_tracks))
    for index in range(tracked_count):
        p0 = source_tracks[index]
        p1 = target_tracks[index]
        x0, y0 = int(round(p0[0] * scale_x)), int(round(p0[1] * scale_y))
        x1, y1 = int(round(p1[0] * scale_x)), int(round(p1[1] * scale_y))
        is_inlier = bool(inlier_mask[index]) if inlier_mask is not None and index < len(inlier_mask) else False
        if inlier_mask is None:
            color = (0, 215, 255)  # amber: matched, but no valid affine/inlier mask
        elif is_inlier:
            color = (0, 235, 40)
            inlier_count += 1
        else:
            color = (0, 0, 255)
            outlier_count += 1
        if 0 <= x1 < preview_size[0] and 0 <= y1 < preview_size[1]:
            if 0 <= x0 < preview_size[0] and 0 <= y0 < preview_size[1]:
                cv2.line(canvas, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
            cv2.circle(canvas, (x1, y1), 3, color, -1, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, 0), (preview_size[0], 20), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        f"FRAME {frame_index + 1}  |  {tracked_count} TRACKED",
        (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA,
    )
    output_path = preview_dir / f"frame_{frame_index:08d}.jpg"
    if not cv2.imwrite(
        str(output_path), canvas,
        [int(cv2.IMWRITE_JPEG_QUALITY), 76],
    ):
        raise RuntimeError(f"Could not write motion preview frame {frame_index + 1}.")

    return {
        "detected": int(len(detected)),
        "tracked": int(tracked_count),
        "inliers": int(inlier_count),
        "outliers": int(outlier_count),
    }


def _write_framing_source_preview(
    preview_dir: Path,
    frame_index: int,
    source_bgr: np.ndarray,
    preview_size: tuple[int, int],
) -> None:
    """Cache a small source-color frame for the interactive output-framing preview."""
    thumbnail = cv2.resize(source_bgr, preview_size, interpolation=cv2.INTER_AREA)
    output_path = preview_dir / f"framing_frame_{frame_index:08d}.jpg"
    if not cv2.imwrite(
        str(output_path), thumbnail,
        [int(cv2.IMWRITE_JPEG_QUALITY), 84],
    ):
        raise RuntimeError(f"Could not write framing preview frame {frame_index + 1}.")


def _fill_missing_motion(motion: np.ndarray) -> np.ndarray:
    """Linearly interpolate failed estimates; use zero if all estimates failed."""
    result = motion.copy()
    frame_indices = np.arange(len(result))
    for column in range(result.shape[1]):
        values = result[:, column]
        valid = np.isfinite(values)
        if np.any(valid):
            result[:, column] = np.interp(
                frame_indices,
                frame_indices[valid],
                values[valid],
            )
        else:
            result[:, column] = 0.0
    return result


def _moving_average(values: np.ndarray, radius: int) -> np.ndarray:
    """Centered moving average with edge replication."""
    radius = max(0, int(radius))
    if radius == 0 or len(values) < 2:
        return values.copy()

    window_size = 2 * radius + 1
    padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
    kernel = np.ones(window_size, dtype=np.float64) / window_size
    smoothed = np.empty_like(values, dtype=np.float64)
    for column in range(values.shape[1]):
        smoothed[:, column] = np.convolve(padded[:, column], kernel, mode="valid")
    return smoothed


def analyze_video(
    input_path: str,
    algorithm: str,
    smoothing_radius: int,
    stabilization_mode: str,
    progress_callback: Any,
) -> dict[str, Any]:
    """Analyze motion once and cache compact grayscale feature previews."""
    timing = probe_video_timing(input_path)
    frame_count_reported = int(timing["frame_count"])
    fps = float(timing["fps"])
    capture = cv2.VideoCapture(input_path)
    if not capture.isOpened():
        raise RuntimeError("OpenCV could not open the selected video.")
    if not math.isfinite(fps) or fps <= 0.01:
        capture.release()
        raise RuntimeError("FFprobe returned an invalid frame rate for the selected video.")

    preview_dir = Path(tempfile.mkdtemp(prefix="video_stabilizer_motion_preview_"))
    preview_stats: list[dict[str, int]] = []
    preview_enabled = True
    framing_preview_enabled = True
    framing_preview_count = 0
    try:
        ok, first_frame = capture.read()
        if not ok or first_frame is None:
            raise RuntimeError("The selected file does not contain a readable video frame.")

        height, width = first_frame.shape[:2]
        previous_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
        # Keep the dock compact enough to remain visible on a 1080p desktop.
        preview_scale = min(280.0 / width, 158.0 / height, 1.0)
        preview_width = max(1, int(round(width * preview_scale)))
        preview_height = max(1, int(round(height * preview_scale)))
        preview_size = (preview_width, preview_height)

        def cache_preview(
            frame_index: int,
            gray: np.ndarray,
            source_bgr: np.ndarray,
            detected_points: np.ndarray,
            source_track_points: np.ndarray,
            target_track_points: np.ndarray,
            inlier_mask: np.ndarray | None,
        ) -> None:
            """Cache diagnostic and framing thumbnails without affecting analysis."""
            nonlocal preview_enabled, framing_preview_enabled, framing_preview_count
            if preview_enabled:
                try:
                    stats = _write_motion_preview_frame(
                        preview_dir, frame_index, gray, detected_points,
                        source_track_points, target_track_points, inlier_mask,
                        preview_size,
                    )
                    preview_stats.append(stats)
                except (OSError, RuntimeError, cv2.error):
                    # Preview is ancillary: cache failures must never abort motion analysis.
                    preview_enabled = False
                    preview_stats.clear()
                    shutil.rmtree(preview_dir, ignore_errors=True)
                    framing_preview_enabled = False
                    framing_preview_count = 0
                    return

            if framing_preview_enabled:
                try:
                    _write_framing_source_preview(
                        preview_dir, frame_index, source_bgr, preview_size
                    )
                    framing_preview_count += 1
                except (OSError, RuntimeError, cv2.error):
                    # Output-framing preview is optional and must not affect export.
                    framing_preview_enabled = False
                    for cached_path in preview_dir.glob("framing_frame_*.jpg"):
                        try:
                            cached_path.unlink()
                        except OSError:
                            pass

        # Frame zero has no preceding frame, so its estimated motion is zero.
        motion_rows: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
        failed_estimates = 0
        processed = 1
        first_preview_written = False

        orb = cv2.ORB_create(nfeatures=2200, scaleFactor=1.2, nlevels=8) if algorithm == "ORB" else None
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False) if algorithm == "ORB" else None

        while True:
            ok, current_frame = capture.read()
            if not ok or current_frame is None:
                break

            current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
            if algorithm == "KLT / Lucas-Kanade":
                (
                    affine, source_tracks, target_tracks,
                    detected_previous, detected_current, inlier_mask,
                ) = _estimate_affine_klt(previous_gray, current_gray)
            else:
                assert orb is not None and matcher is not None
                (
                    affine, source_tracks, target_tracks,
                    detected_previous, detected_current, inlier_mask,
                ) = _estimate_affine_orb(previous_gray, current_gray, orb, matcher)

            # Save frame zero only once we have the detector responses generated
            # by the same first tracking operation used for the motion estimate.
            if preview_enabled and not first_preview_written:
                cache_preview(
                    0, previous_gray, first_frame, detected_previous,
                    np.empty((0, 2), dtype=np.float32),
                    np.empty((0, 2), dtype=np.float32), None,
                )
                first_preview_written = preview_enabled

            if affine is None:
                motion_rows.append((math.nan, math.nan, math.nan))
                failed_estimates += 1
            else:
                # Keep precisely the same affine-derived motion values as before.
                dx = float(affine[0, 2])
                dy = float(affine[1, 2])
                angle = math.atan2(float(affine[1, 0]), float(affine[0, 0]))
                motion_rows.append((dx, dy, angle))

            if preview_enabled:
                cache_preview(
                    processed, current_gray, current_frame, detected_current,
                    source_tracks, target_tracks, inlier_mask,
                )

            previous_gray = current_gray
            processed += 1
            if processed % 5 == 0 or processed == frame_count_reported:
                progress_callback(processed, frame_count_reported or 0)

        capture.release()

        # Single-frame clips do not enter the pairwise tracking loop.
        if preview_enabled and not first_preview_written:
            if algorithm == "KLT / Lucas-Kanade":
                detected = cv2.goodFeaturesToTrack(
                    previous_gray, maxCorners=1800, qualityLevel=0.01,
                    minDistance=8, blockSize=7, useHarrisDetector=False,
                )
                detected_points = (
                    detected.reshape(-1, 2) if detected is not None
                    else np.empty((0, 2), dtype=np.float32)
                )
            else:
                assert orb is not None
                keypoints, _descriptors = orb.detectAndCompute(previous_gray, None)
                detected_points = np.float32([kp.pt for kp in keypoints]) if keypoints else np.empty((0, 2), dtype=np.float32)
            cache_preview(
                0, previous_gray, first_frame, detected_points,
                np.empty((0, 2), dtype=np.float32),
                np.empty((0, 2), dtype=np.float32), None,
            )

        motion = np.asarray(motion_rows, dtype=np.float64)
        motion = _fill_missing_motion(motion)
        motion[:, 2] = np.unwrap(motion[:, 2])

        trajectory = np.cumsum(motion, axis=0)
        if stabilization_mode == "Tripod lock (attempt)":
            # Attempt to hold the camera at its first-frame pose: cancel all
            # estimated global translation and rotation rather than merely smoothing it.
            reference_pose = trajectory[0].copy()
            corrections = reference_pose - trajectory
        else:
            smoothed_trajectory = _moving_average(trajectory, smoothing_radius)
            corrections = smoothed_trajectory - trajectory

        if len(preview_stats) != len(corrections):
            # A preview is ancillary. If its cache is incomplete, remove it
            # rather than presenting a misleading frame index in the UI.
            shutil.rmtree(preview_dir, ignore_errors=True)
            preview_dir_value: str | None = None
            preview_stats = []
            framing_preview_available = False
        else:
            preview_dir_value = str(preview_dir)
            framing_preview_available = (
                framing_preview_enabled and framing_preview_count == len(corrections)
            )
            if not framing_preview_available:
                for cached_path in preview_dir.glob("framing_frame_*.jpg"):
                    try:
                        cached_path.unlink()
                    except OSError:
                        pass

        return {
            "corrections": corrections,
            "width": width,
            "height": height,
            "fps": fps,
            "fps_rational": timing["fps_rational"],
            "timing": timing,
            "frame_count": len(corrections),
            "reported_frame_count": frame_count_reported,
            "failed_estimates": failed_estimates,
            "algorithm": algorithm,
            "smoothing_radius": smoothing_radius,
            "stabilization_mode": stabilization_mode,
            "preview_dir": preview_dir_value,
            "preview_stats": preview_stats,
            "framing_preview_available": framing_preview_available,
        }
    except Exception:
        capture.release()
        shutil.rmtree(preview_dir, ignore_errors=True)
        raise


def total_zoom_factor(crop_per_edge_percent: float, zoom_percent: float) -> float:
    """Convert crop-per-edge and extra zoom controls into a uniform scale."""
    crop = max(0.0, min(float(crop_per_edge_percent), 24.0)) / 100.0
    zoom = max(0.0, min(float(zoom_percent), 50.0)) / 100.0
    crop_scale = 1.0 / (1.0 - 2.0 * crop)
    return crop_scale * (1.0 + zoom)


def make_transform_matrices(
    corrections: np.ndarray,
    width: int,
    height: int,
    scale: float,
) -> np.ndarray:
    """Build one 2x3 output transform per frame, before manual centre shift."""
    center = (width / 2.0, height / 2.0)
    matrices = np.empty((len(corrections), 2, 3), dtype=np.float64)

    for index, (dx, dy, angle_radians) in enumerate(corrections):
        # OpenCV's positive getRotationMatrix2D angle uses the opposite sign
        # from the image-coordinate affine angle extracted above.
        matrix = cv2.getRotationMatrix2D(
            center,
            -math.degrees(float(angle_radians)),
            float(scale),
        )
        matrix[0, 2] += float(dx)
        matrix[1, 2] += float(dy)
        matrices[index] = matrix

    return matrices


def output_frame_corners_in_source(
    transform: np.ndarray, width: int, height: int
) -> np.ndarray:
    """Map the exported output-frame corners back into source-image coordinates.

    ``transform`` is the same forward source-to-output affine matrix passed to
    ``cv2.warpAffine`` during export.  Its inverse therefore identifies the
    quadrilateral in the original frame that contributes to the exported image.
    The returned coordinates are floating-point pixel-center coordinates.
    """
    inverse = cv2.invertAffineTransform(
        np.asarray(transform, dtype=np.float64)
    )
    output_corners = np.array(
        [
            [0.0, 0.0],
            [float(width - 1), 0.0],
            [float(width - 1), float(height - 1)],
            [0.0, float(height - 1)],
        ],
        dtype=np.float64,
    )
    return output_corners @ inverse[:, :2].T + inverse[:, 2]


def prepare_black_bar_geometry(
    matrices: np.ndarray, width: int, height: int
) -> dict[str, np.ndarray]:
    """Precompute inverse affine geometry for exact all-frame border checks.

    The transforms must be the same forward source-to-output matrices used by
    the export loop, before the user's live X/Y translation is added. The
    inverse linear parts are cached so dragging either shift slider requires
    only a fast vectorized matrix multiply, even for long clips.
    """
    matrices = np.asarray(matrices, dtype=np.float64)
    if matrices.ndim != 3 or matrices.shape[1:] != (2, 3) or len(matrices) == 0:
        raise ValueError("Expected one 2x3 affine transform per analyzed frame.")

    linear = matrices[:, :, :2]
    determinants = np.linalg.det(linear)
    if np.any(np.abs(determinants) < 1e-12):
        raise ValueError("At least one stabilization transform is not invertible.")

    inverse_linear = np.linalg.inv(linear)
    output_corners = np.array(
        [
            [0.0, 0.0],
            [float(width - 1), 0.0],
            [float(width - 1), float(height - 1)],
            [0.0, float(height - 1)],
        ],
        dtype=np.float64,
    )
    return {
        "inverse_linear": inverse_linear,
        "translation": matrices[:, :, 2].copy(),
        "output_corners": output_corners,
    }


def evaluate_black_bar_risk(
    geometry: dict[str, np.ndarray],
    width: int,
    height: int,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    tolerance: float = 1e-5,
) -> dict[str, Any]:
    """Check the selected X/Y shift against every frame's actual affine crop.

    For each frame, the four corners of the exported output canvas are mapped
    back into source coordinates. Since affine transforms preserve convexity,
    all four corners being inside the source rectangle guarantees that the
    entire output canvas is geometrically covered by source pixels. This tests
    the actual selected X/Y pair; it does not approximate the feasible region
    with a smaller axis-aligned rectangle.
    """
    inverse_linear = geometry["inverse_linear"]
    translations = geometry["translation"]
    output_corners = geometry["output_corners"]
    if len(inverse_linear) == 0:
        return {
            "has_black_bars": False, "bad_frame_count": 0,
            "first_bad_frame": None, "max_overflow_px": 0.0,
            "frame_count": 0,
        }

    shifted_translation = translations + np.array(
        [float(shift_x), float(shift_y)], dtype=np.float64
    )[None, :]
    output_relative = output_corners[None, :, :] - shifted_translation[:, None, :]
    # Row-vector form of A^-1 * (output - translation).
    source_points = np.matmul(
        output_relative, np.transpose(inverse_linear, (0, 2, 1))
    )

    x = source_points[:, :, 0]
    y = source_points[:, :, 1]
    outside = (
        (x < -tolerance)
        | (x > float(width - 1) + tolerance)
        | (y < -tolerance)
        | (y > float(height - 1) + tolerance)
    )
    bad_frames = np.flatnonzero(np.any(outside, axis=1))

    overflow = np.maximum.reduce(
        [
            np.maximum(0.0, -x),
            np.maximum(0.0, x - float(width - 1)),
            np.maximum(0.0, -y),
            np.maximum(0.0, y - float(height - 1)),
        ]
    )
    return {
        "has_black_bars": bool(len(bad_frames)),
        "bad_frame_count": int(len(bad_frames)),
        "first_bad_frame": int(bad_frames[0]) if len(bad_frames) else None,
        "max_overflow_px": float(np.max(overflow)) if overflow.size else 0.0,
        "frame_count": int(len(inverse_linear)),
    }



# ---------------------------------------------------------------------------
# Tkinter application
# ---------------------------------------------------------------------------


class VideoStabilizerApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(APP_TITLE)
        self.is_macos = sys.platform == "darwin"
        self._configure_platform_appearance()
        self._configure_macos_compact_fonts()

        # Use Tk's reported logical display dimensions. Aqua handles Retina
        # backing-scale rendering; do not force tk scaling to 2.0. The layout
        # therefore sizes to the usable MacBook display rather than physical
        # Retina pixels. Fedora retains the previous application colors.
        screen_width = max(800, int(self.root.winfo_screenwidth()))
        screen_height = max(650, int(self.root.winfo_screenheight()))
        min_width = min(1140, max(800, screen_width - 40))
        min_height = min(680, max(600, screen_height - 80))
        window_width = min(1680, max(min_width, int(screen_width * 0.96)))
        window_height = min(900, max(min_height, int(screen_height * 0.88)))
        window_width = min(window_width, screen_width - 20)
        window_height = min(window_height, screen_height - 40)
        self.root.geometry(f"{window_width}x{window_height}")
        self.root.minsize(min_width, min_height)

        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.busy = False
        self.input_path = tk.StringVar()
        self.output_path = tk.StringVar()
        self.video_info = tk.StringVar(value="No video selected.")
        self.status = tk.StringVar(value="Choose a video to begin.")
        self.algorithm = tk.StringVar(value="KLT / Lucas-Kanade")
        self.stabilization_mode = tk.StringVar(value="Smooth stabilization")
        self.smoothing_radius = tk.IntVar(value=15)
        self.smoothing_radius_text = tk.StringVar(value="15")
        self.crop_percent = tk.DoubleVar(value=5.0)
        self.zoom_percent = tk.DoubleVar(value=0.0)
        self.shift_x = tk.IntVar(value=0)
        self.shift_y = tk.IntVar(value=0)
        self.shift_x_text = tk.StringVar(value="0")
        self.shift_y_text = tk.StringVar(value="0")
        self.shift_warning_text = tk.StringVar(value="Analyze a clip to evaluate black-bar risk.")
        self.container = tk.StringVar(value="MP4")
        self.video_codec = tk.StringVar(value="")
        self.keep_audio = tk.BooleanVar(value=True)
        self.reencode_audio = tk.BooleanVar(value=False)
        self.audio_codec = tk.StringVar(value="AAC")
        self.encoding_backend = tk.StringVar(value="CPU (software)")
        self.quality_value = tk.IntVar(value=18)
        self.quality_value_text = tk.StringVar(value="18")
        self.quality_label_text = tk.StringVar(value="CRF")
        self.quality_description_text = tk.StringVar(
            value="Lower values preserve more quality and create larger files."
        )
        self._quality_signature: tuple[str, str] | None = None
        self.speed_preset = tk.StringVar(value="Balanced")
        ffmpeg_path = find_external_tool("ffmpeg")
        ffmpeg_encoders = _ffmpeg_encoder_listing(ffmpeg_path) if ffmpeg_path else ""
        self.cpu_encoder_names = _parse_ffmpeg_encoder_names(ffmpeg_encoders)
        self.audio_encoder_names = _parse_ffmpeg_audio_encoder_names(ffmpeg_encoders)
        self.vulkan_capabilities: dict[str, Any] = {}
        self.vulkan_status = tk.StringVar(value="Vulkan Video has not been tested yet.")
        self.vulkan_test_running = False
        self.encoder_info = tk.StringVar(
            value=(
                "Encoder used: not started. OpenCV corrects frames; FFmpeg always encodes. "
                "Vulkan mode uses AV1 (av1_vulkan) with NV12 conversion and hwupload."
            )
        )

        self.analysis: dict[str, Any] | None = None
        self.shift_bounds: dict[str, float] | None = None  # retained for compatibility; not used for warnings
        self.limits_dirty = False
        self.black_bar_geometry: dict[str, np.ndarray] | None = None
        self.black_bar_geometry_error: str | None = None
        self._black_bar_refresh_job: str | None = None
        # Low-resolution grayscale/feature-overlay previews are stored in a
        # temporary directory and loaded on demand as the user scrubs frames.
        self.motion_preview_dir: Path | None = None
        self.motion_preview_stats: list[dict[str, int]] = []
        self.motion_preview_photo: tk.PhotoImage | None = None
        self.motion_preview_index = tk.IntVar(value=0)
        self.motion_preview_scale: tk.Scale | None = None
        self.motion_preview_image: ttk.Label | None = None
        self.motion_preview_prev_button: ttk.Button | None = None
        self.motion_preview_next_button: ttk.Button | None = None
        self.motion_preview_info_text = tk.StringVar(
            value="Run motion analysis to inspect detected and tracked features."
        )
        # This preview applies the current full-resolution stabilization transform
        # to a cached low-resolution source frame. It is independent of export.
        self.framing_preview_image: ttk.Label | None = None
        self.framing_preview_photo: tk.PhotoImage | None = None
        self.framing_preview_scale: tk.Scale | None = None
        self.framing_preview_prev_button: ttk.Button | None = None
        self.framing_preview_next_button: ttk.Button | None = None
        self.framing_preview_index = tk.IntVar(value=0)
        self.framing_preview_info_text = tk.StringVar(
            value="Run motion analysis to see the full original frame with the expected export area outlined in green."
        )
        self.shift_x_scale: tk.Scale | None = None
        self.shift_y_scale: tk.Scale | None = None
        self.quality_scale: tk.Scale | None = None
        self.quality_value_entry: ttk.Entry | None = None
        self.smoothing_entry: ttk.Entry | None = None
        self.smoothing_scale: tk.Scale | None = None
        self.shift_x_entry: ttk.Entry | None = None
        self.shift_y_entry: ttk.Entry | None = None
        self.stabilization_mode_box: ttk.Combobox | None = None
        self.progress: ttk.Progressbar | None = None
        self.analyze_button: ttk.Button | None = None
        self.export_button: ttk.Button | None = None
        self.limits_button: ttk.Button | None = None
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._update_stabilization_mode_controls()
        self._update_audio_controls()
        self._update_encoding_controls()
        self.root.after(100, self._poll_events)
        self.root.after(400, self._refresh_vulkan_detection)

    def _configure_platform_appearance(self) -> None:
        """Use native macOS Aqua appearance while preserving Fedora defaults."""
        if not self.is_macos:
            return

        style = ttk.Style(self.root)
        try:
            if "aqua" in style.theme_names():
                style.theme_use("aqua")
        except tk.TclError:
            pass

        # "auto" delegates Light/Dark appearance to macOS System Settings.
        try:
            self.root.attributes("-appearance", "auto")
        except tk.TclError:
            try:
                self.root.update_idletasks()
                self.root.tk.call(
                    "tk::unsupported::MacWindowStyle",
                    "appearance", self.root._w, "auto"
                )
            except tk.TclError:
                pass

        # Tk/Aqua updates semantic colors when these events arrive. The
        # callback only requests a redraw; it does not impose a fixed palette.
        for event_name in ("<<AppearanceChanged>>", "<<DarkAqua>>", "<<LightAqua>>"):
            try:
                self.root.bind(event_name, self._on_macos_appearance_changed, add="+")
            except tk.TclError:
                pass

    def _configure_macos_compact_fonts(self) -> None:
        """Slightly reduce Tk named fonts on macOS to prevent clipped controls.

        Aqua already handles Retina backing-scale rendering. This changes font
        sizes only; it deliberately does not alter Tk's global DPI scaling,
        screen resolution, widget scaling factors, or Fedora styling. Named
        Tk fonts are modified in place so existing and subsequently created
        widgets that reference them both receive the compact size.
        """
        if not self.is_macos:
            return

        compact_factor = 0.88
        try:
            for font_name in tkfont.names(root=self.root):
                try:
                    font = tkfont.nametofont(font_name, root=self.root)
                    current_size = int(font.cget("size"))
                    if current_size == 0:
                        continue

                    # Tk uses positive point sizes and negative pixel sizes.
                    if current_size > 0:
                        smaller_size = max(8, int(round(current_size * compact_factor)))
                    else:
                        smaller_size = -max(9, int(round(abs(current_size) * compact_factor)))

                    if smaller_size != current_size:
                        font.configure(size=smaller_size)
                except (tk.TclError, TypeError, ValueError):
                    # Some platform-provided named fonts may be immutable.
                    continue

            # Aqua ttk styles can use theme-specific font defaults rather than
            # TkDefaultFont directly. Set the general ttk font explicitly while
            # retaining a slightly larger (but also reduced) heading font.
            style = ttk.Style(self.root)
            style.configure(".", font="TkDefaultFont")
            for style_name in (
                "TLabel", "TButton", "TEntry", "TCombobox",
                "TCheckbutton", "TRadiobutton", "TMenubutton",
            ):
                style.configure(style_name, font="TkDefaultFont")
            style.configure("TLabelframe.Label", font="TkHeadingFont")

            # Classic Tk widgets (notably tk.Scale) use the option database.
            self.root.option_add("*Font", "TkDefaultFont")
            self.root.option_add("*Scale*Font", "TkDefaultFont")
        except tk.TclError:
            # Keep the native Aqua theme even if a Tcl/Tk build restricts one
            # of the font or style operations.
            pass

    def _on_macos_appearance_changed(self, _event: Any = None) -> None:
        """Redraw previews after macOS changes between Light and Dark Aqua."""
        if not self.is_macos:
            return
        try:
            self.root.update_idletasks()
        except tk.TclError:
            return

    def _label_color_options(self, fallback_color: str) -> dict[str, str]:
        """Keep established Fedora colors; let Aqua choose semantic text colors."""
        if self.is_macos:
            return {}
        return {"foreground": fallback_color}

    def _walk_widgets(self, parent: tk.Misc):
        """Yield all descendant widgets, including those in nested frames."""
        for child in parent.winfo_children():
            yield child
            yield from self._walk_widgets(child)

    def _install_responsive_label_wrapping(self) -> None:
        """Make explanatory labels wrap to their actual allocated grid width.

        The previous fixed wraplength values were larger than the narrow
        columns on some MacBook layouts. This caused long descriptions to
        extend beyond their panels instead of wrapping. Labels with an
        explicit wraplength, and long explanatory labels without one, are
        made horizontally stretchable and resized whenever their cell changes.
        """
        self._responsive_wrap_widgets: list[ttk.Label] = []
        self._responsive_wrap_jobs: dict[ttk.Label, str] = {}

        for widget in self._walk_widgets(self.root):
            if not isinstance(widget, ttk.Label):
                continue
            if widget.winfo_manager() != "grid":
                continue

            try:
                existing_wrap = int(widget.cget("wraplength") or 0)
                label_text = str(widget.cget("text") or "")
            except (tk.TclError, TypeError, ValueError):
                continue

            # Explicitly wrapped dynamic labels (status/preview descriptions)
            # are included even when their current StringVar text is short.
            if existing_wrap <= 0 and len(label_text) < 38:
                continue

            # A modest provisional width avoids the old oversized hardcoded
            # wrap lengths influencing geometry negotiation at startup.
            try:
                widget.configure(wraplength=180)
                grid_options = widget.grid_info()
                sticky = str(grid_options.get("sticky", ""))
                if "w" not in sticky:
                    sticky += "w"
                if "e" not in sticky:
                    sticky += "e"
                widget.grid_configure(sticky=sticky)
            except tk.TclError:
                continue

            self._responsive_wrap_widgets.append(widget)
            widget.bind(
                "<Configure>",
                lambda _event, target=widget: self._schedule_label_wrap_update(target),
                add="+",
            )
            try:
                widget.master.bind(
                    "<Configure>",
                    lambda _event, target=widget: self._schedule_label_wrap_update(target),
                    add="+",
                )
            except tk.TclError:
                pass

        # Also refresh all labels after top-level resizing. Individual label
        # Configure events handle column changes; this catches first layout.
        self.root.bind("<Configure>", self._schedule_all_label_wrap_updates, add="+")
        self.root.after_idle(self._refresh_all_label_wraps)

    def _schedule_label_wrap_update(self, widget: ttk.Label) -> None:
        """Coalesce geometry events and update one label after Tk settles."""
        if not widget.winfo_exists() or widget in self._responsive_wrap_jobs:
            return
        try:
            job = self.root.after_idle(
                lambda target=widget: self._update_label_wraplength(target)
            )
            self._responsive_wrap_jobs[widget] = job
        except tk.TclError:
            pass

    def _schedule_all_label_wrap_updates(self, _event: Any = None) -> None:
        for widget in getattr(self, "_responsive_wrap_widgets", ()):
            self._schedule_label_wrap_update(widget)

    def _refresh_all_label_wraps(self) -> None:
        for widget in getattr(self, "_responsive_wrap_widgets", ()):
            self._update_label_wraplength(widget)

    def _update_label_wraplength(self, widget: ttk.Label) -> None:
        """Set a label's wrap length from its real on-screen cell width."""
        self._responsive_wrap_jobs.pop(widget, None)
        try:
            if not widget.winfo_exists() or widget.winfo_manager() != "grid":
                return
            available = int(widget.winfo_width())
            if available <= 1:
                info = widget.grid_info()
                col = int(info.get("column", 0))
                row = int(info.get("row", 0))
                span = int(info.get("columnspan", 1))
                _x, _y, cell_width, _height = widget.master.grid_bbox(
                    col, row, col + span - 1, row
                )
                available = int(cell_width)
            if available <= 1:
                return

            # Leave room for internal padding/borders. A small lower bound
            # prevents pathological character-by-character wrapping in a
            # temporarily narrow cell during interactive window resizing.
            target_wrap = max(1, available - 12)
            current_wrap = int(widget.cget("wraplength") or 0)
            if abs(target_wrap - current_wrap) >= 2:
                widget.configure(wraplength=target_wrap)
        except (tk.TclError, TypeError, ValueError):
            return

    def _build_ui(self) -> None:
        """Build a compact three-column layout with independently step-able previews."""
        outer = ttk.Frame(self.root, padding=9)
        outer.pack(fill="both", expand=True)
        for column, weight in enumerate((11, 10, 8)):
            outer.columnconfigure(column, weight=weight)
        outer.rowconfigure(1, weight=1)

        # File selection spans the full window so long paths remain readable.
        file_frame = ttk.LabelFrame(outer, text="Input and output", padding=8)
        file_frame.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 7))
        file_frame.columnconfigure(1, weight=1)
        ttk.Label(file_frame, text="Input video").grid(row=0, column=0, sticky="w")
        ttk.Entry(file_frame, textvariable=self.input_path).grid(
            row=0, column=1, sticky="ew", padx=6
        )
        ttk.Button(file_frame, text="Browse…", command=self._choose_input).grid(
            row=0, column=2
        )
        ttk.Label(file_frame, text="Output file").grid(
            row=1, column=0, sticky="w", pady=(5, 0)
        )
        ttk.Entry(file_frame, textvariable=self.output_path).grid(
            row=1, column=1, sticky="ew", padx=6, pady=(5, 0)
        )
        ttk.Button(file_frame, text="Save as…", command=self._choose_output).grid(
            row=1, column=2, pady=(5, 0)
        )
        ttk.Label(
            file_frame,
            textvariable=self.video_info,
            **self._label_color_options("#555555"),
            wraplength=1250,
        ).grid(row=2, column=0, columnspan=3, sticky="w", pady=(5, 0))

        # Preserve the original control columns and place the two scrub previews
        # together in a dedicated third column.
        main_frame = ttk.Frame(outer)
        main_frame.grid(row=1, column=0, columnspan=3, sticky="nsew")
        main_frame.columnconfigure(0, weight=11, minsize=395)
        main_frame.columnconfigure(1, weight=10, minsize=390)
        main_frame.columnconfigure(2, weight=8, minsize=320)
        main_frame.rowconfigure(0, weight=1)

        left_frame = ttk.Frame(main_frame)
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        left_frame.columnconfigure(0, weight=1)

        tracking_frame = ttk.LabelFrame(
            left_frame, text="Motion tracking and smoothing", padding=8
        )
        tracking_frame.pack(fill="x", pady=(0, 7))
        tracking_frame.columnconfigure(1, weight=1)
        ttk.Label(tracking_frame, text="Tracking algorithm").grid(
            row=0, column=0, sticky="w"
        )
        algorithm_box = ttk.Combobox(
            tracking_frame,
            textvariable=self.algorithm,
            values=("KLT / Lucas-Kanade", "ORB"),
            state="readonly",
            width=22,
        )
        algorithm_box.grid(row=0, column=1, sticky="w", padx=8)
        algorithm_box.bind("<<ComboboxSelected>>", self._mark_analysis_stale)
        ttk.Label(
            tracking_frame,
            text="KLT is usually smoother on ordinary footage; ORB can help when feature points are less consistent.",
            wraplength=570,
            **self._label_color_options("#555555"),
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(3, 0))

        ttk.Label(tracking_frame, text="Stabilization mode").grid(
            row=2, column=0, sticky="w", pady=(5, 0)
        )
        self.stabilization_mode_box = ttk.Combobox(
            tracking_frame,
            textvariable=self.stabilization_mode,
            values=("Smooth stabilization", "Tripod lock (attempt)"),
            state="readonly",
            width=24,
        )
        self.stabilization_mode_box.grid(row=2, column=1, sticky="w", padx=8, pady=(5, 0))
        self.stabilization_mode_box.bind("<<ComboboxSelected>>", self._stabilization_mode_changed)
        ttk.Label(
            tracking_frame,
            text="Tripod lock attempts to cancel all estimated global translation and rotation, holding the first-frame composition. Pans will be removed; moving foreground subjects can confuse tracking.",
            wraplength=570,
            **self._label_color_options("#555555"),
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(3, 0))

        ttk.Label(tracking_frame, text="Smoothing radius (frames)").grid(
            row=4, column=0, sticky="w", pady=(5, 0)
        )
        self.smoothing_scale = tk.Scale(
            tracking_frame,
            variable=self.smoothing_radius,
            from_=1,
            to=60,
            orient="horizontal",
            resolution=1,
            showvalue=False,
            length=270,
            command=lambda _value: self._smoothing_scale_changed(),
        )
        self.smoothing_scale.grid(row=4, column=1, sticky="ew", padx=8, pady=(2, 0))
        self.smoothing_entry = ttk.Entry(
            tracking_frame, textvariable=self.smoothing_radius_text, width=7
        )
        self.smoothing_entry.grid(row=4, column=2, sticky="e", pady=(2, 0))
        self.smoothing_entry.bind("<Return>", self._commit_smoothing_radius)
        self.smoothing_entry.bind("<FocusOut>", self._commit_smoothing_radius)
        ttk.Label(
            tracking_frame,
            text="Enter 1–60 frames. Larger values smooth over a longer window; Tripod lock disables this setting.",
            **self._label_color_options("#555555"),
        ).grid(row=5, column=0, columnspan=3, sticky="w")

        view_frame = ttk.LabelFrame(
            left_frame, text="Crop, zoom, and framing", padding=8
        )
        view_frame.pack(fill="both", expand=True)
        view_frame.columnconfigure(1, weight=1)

        ttk.Label(view_frame, text="Crop per edge (%)").grid(
            row=0, column=0, sticky="w"
        )
        crop_scale = tk.Scale(
            view_frame,
            variable=self.crop_percent,
            from_=0,
            to=20,
            orient="horizontal",
            resolution=0.5,
            showvalue=True,
            length=255,
            command=lambda _value: self._mark_limits_stale(),
        )
        crop_scale.grid(row=0, column=1, columnspan=3, sticky="ew", padx=8)
        ttk.Label(
            view_frame,
            text="Crop all edges equally, then scale back to frame size.",
            wraplength=180,
            **self._label_color_options("#555555"),
        ).grid(row=1, column=0, columnspan=4, sticky="ew", pady=(0, 3))

        ttk.Label(view_frame, text="Zoom (%)").grid(
            row=2, column=0, sticky="w"
        )
        zoom_scale = tk.Scale(
            view_frame,
            variable=self.zoom_percent,
            from_=0,
            to=50,
            orient="horizontal",
            resolution=0.5,
            showvalue=True,
            length=255,
            command=lambda _value: self._mark_limits_stale(),
        )
        zoom_scale.grid(row=2, column=1, columnspan=3, sticky="ew", padx=8)
        ttk.Label(
            view_frame,
            text="Scales the image up by up to 50% to hide exposed edges.",
            wraplength=180,
            **self._label_color_options("#555555"),
        ).grid(row=3, column=0, columnspan=4, sticky="ew", pady=(0, 3))

        ttk.Separator(view_frame).grid(
            row=4, column=0, columnspan=4, sticky="ew", pady=5
        )
        ttk.Label(view_frame, text="Horizontal position shift (pixels)").grid(
            row=5, column=0, sticky="w"
        )
        self.shift_x_scale = tk.Scale(
            view_frame,
            variable=self.shift_x,
            from_=-1,
            to=1,
            orient="horizontal",
            resolution=1,
            showvalue=False,
            length=255,
            state="disabled",
            command=lambda _value: self._shift_scale_changed("x"),
        )
        self.shift_x_scale.grid(row=5, column=1, sticky="ew", padx=8)
        self.shift_x_entry = ttk.Entry(view_frame, textvariable=self.shift_x_text, width=8)
        self.shift_x_entry.grid(row=5, column=2, sticky="w")
        self.shift_x_entry.bind("<Return>", lambda _event: self._commit_shift_entry("x"))
        self.shift_x_entry.bind("<FocusOut>", lambda _event: self._commit_shift_entry("x"))
        ttk.Label(view_frame, text="Left (−)  ←  →  (+) Right").grid(row=5, column=3, sticky="w", padx=(5, 0))

        ttk.Label(view_frame, text="Vertical position shift (pixels)").grid(
            row=6, column=0, sticky="w", pady=(2, 0)
        )
        self.shift_y_scale = tk.Scale(
            view_frame,
            variable=self.shift_y,
            from_=-1,
            to=1,
            orient="horizontal",
            resolution=1,
            showvalue=False,
            state="disabled",
            length=255,
            command=lambda _value: self._shift_scale_changed("y"),
        )
        self.shift_y_scale.grid(row=6, column=1, sticky="ew", padx=8, pady=(2, 0))
        self.shift_y_entry = ttk.Entry(view_frame, textvariable=self.shift_y_text, width=8)
        self.shift_y_entry.grid(row=6, column=2, sticky="w", pady=(2, 0))
        self.shift_y_entry.bind("<Return>", lambda _event: self._commit_shift_entry("y"))
        self.shift_y_entry.bind("<FocusOut>", lambda _event: self._commit_shift_entry("y"))
        ttk.Label(view_frame, text="Up (−)  ←  →  (+) Down").grid(row=6, column=3, sticky="w", padx=(5, 0), pady=(2, 0))

        self.shift_limit_text = tk.StringVar(
            value="The exact all-frame check evaluates the selected X/Y shift against every output transform."
        )
        ttk.Label(
            view_frame,
            textvariable=self.shift_limit_text,
            wraplength=650,
            **self._label_color_options("#333333"),
        ).grid(row=7, column=0, columnspan=4, sticky="ew", pady=(5, 1))
        ttk.Label(
            view_frame,
            textvariable=self.shift_warning_text,
            wraplength=650,
            **self._label_color_options("#a34b00"),
        ).grid(row=8, column=0, columnspan=4, sticky="ew", pady=(2, 1))
        self.limits_button = ttk.Button(
            view_frame,
            text="Recheck all-frame black-bar risk",
            command=self._recalculate_limits,
            state="disabled",
        )
        self.limits_button.grid(row=9, column=0, columnspan=4, sticky="w", pady=(3, 0))

        export_frame = ttk.LabelFrame(
            main_frame, text="FFmpeg encoding and audio", padding=8
        )
        export_frame.grid(row=0, column=1, sticky="nsew", padx=(0, 7))
        export_frame.columnconfigure(1, weight=1)
        export_frame.columnconfigure(3, weight=1)

        ttk.Label(export_frame, text="Container").grid(row=0, column=0, sticky="w")
        container_box = ttk.Combobox(
            export_frame,
            textvariable=self.container,
            values=tuple(CONTAINERS),
            state="readonly",
            width=10,
        )
        container_box.grid(row=0, column=1, sticky="w", padx=6)
        container_box.bind("<<ComboboxSelected>>", self._container_changed)

        ttk.Label(export_frame, text="Video codec").grid(
            row=0, column=2, sticky="w", padx=(8, 0)
        )
        self.video_codec_box = ttk.Combobox(
            export_frame,
            textvariable=self.video_codec,
            state="readonly",
            width=22,
        )
        self.video_codec_box.grid(row=0, column=3, sticky="ew", padx=(6, 0))
        self.video_codec_box.bind("<<ComboboxSelected>>", self._encoding_selection_changed)

        ttk.Label(export_frame, text="Encoding backend").grid(
            row=1, column=0, sticky="w", pady=(7, 0)
        )
        self.backend_box = ttk.Combobox(
            export_frame,
            textvariable=self.encoding_backend,
            values=("CPU (software)", "Vulkan Video (GPU)"),
            state="readonly",
            width=24,
        )
        self.backend_box.grid(row=1, column=1, sticky="ew", padx=6, pady=(7, 0))
        self.backend_box.bind("<<ComboboxSelected>>", self._backend_changed)
        self.vulkan_test_button = ttk.Button(
            export_frame,
            text="Test Vulkan",
            command=self._refresh_vulkan_detection,
        )
        self.vulkan_test_button.grid(row=1, column=3, sticky="e", pady=(7, 0))

        ttk.Label(export_frame, textvariable=self.quality_label_text).grid(
            row=2, column=0, sticky="w", pady=(7, 0)
        )
        self.quality_scale = tk.Scale(
            export_frame,
            variable=self.quality_value,
            from_=0,
            to=63,
            orient="horizontal",
            resolution=1,
            showvalue=False,
            length=300,
            command=lambda _value: self._quality_scale_changed(),
        )
        self.quality_scale.grid(row=2, column=1, columnspan=2, sticky="ew", padx=6, pady=(7, 0))
        self.quality_value_entry = ttk.Entry(
            export_frame, textvariable=self.quality_value_text, width=7
        )
        self.quality_value_entry.grid(row=2, column=3, sticky="w", padx=(6, 0), pady=(7, 0))
        self.quality_value_entry.bind("<Return>", self._commit_quality_value)
        self.quality_value_entry.bind("<FocusOut>", self._commit_quality_value)
        ttk.Label(
            export_frame,
            textvariable=self.quality_description_text,
            wraplength=560,
            **self._label_color_options("#555555"),
        ).grid(row=3, column=0, columnspan=4, sticky="w", pady=(3, 1))

        ttk.Label(export_frame, text="Encoding speed").grid(
            row=4, column=0, sticky="w", pady=(5, 0)
        )
        self.speed_box = ttk.Combobox(
            export_frame,
            textvariable=self.speed_preset,
            values=SPEED_PRESETS,
            state="readonly",
            width=30,
        )
        self.speed_box.grid(row=4, column=1, columnspan=3, sticky="ew", padx=6, pady=(5, 0))
        self.speed_box.bind("<<ComboboxSelected>>", lambda _event: self._update_encoder_selection_text())

        ttk.Label(
            export_frame,
            text=(
                "OpenCV handles motion analysis and frame correction; FFmpeg always encodes. "
                "Vulkan uses AV1 with explicit device initialization, NV12 conversion and hwupload. "
                "CPU codec choices are filtered against the encoders in your installed FFmpeg."
            ),
            wraplength=560,
            **self._label_color_options("#555555"),
        ).grid(row=5, column=0, columnspan=4, sticky="w", pady=(5, 0))

        ttk.Separator(export_frame).grid(
            row=6, column=0, columnspan=4, sticky="ew", pady=6
        )
        ttk.Checkbutton(
            export_frame,
            text="Keep original audio track",
            variable=self.keep_audio,
            command=self._update_audio_controls,
        ).grid(row=7, column=0, columnspan=2, sticky="w")
        ttk.Label(export_frame, text="Audio codec").grid(
            row=7, column=2, sticky="w", padx=(8, 0)
        )
        self.audio_codec_box = ttk.Combobox(
            export_frame,
            textvariable=self.audio_codec,
            state="readonly",
            width=22,
        )
        self.audio_codec_box.grid(row=7, column=3, sticky="ew", padx=(6, 0))
        ttk.Checkbutton(
            export_frame,
            text="Re-encode audio instead of copying it",
            variable=self.reencode_audio,
            command=self._update_audio_controls,
        ).grid(row=8, column=0, columnspan=2, sticky="w", pady=(2, 0))
        ttk.Label(
            export_frame,
            text=(
                "Audio copying/re-encoding is handled by FFmpeg after video encoding. "
                "MP3 uses libmp3lame and is normalized to stereo 48 kHz for compatibility."
            ),
            wraplength=560,
            **self._label_color_options("#555555"),
        ).grid(row=9, column=0, columnspan=4, sticky="w", pady=(4, 0))
        ttk.Label(
            export_frame,
            textvariable=self.vulkan_status,
            wraplength=560,
            **self._label_color_options("#555555"),
        ).grid(row=10, column=0, columnspan=4, sticky="w", pady=(5, 0))
        ttk.Label(
            export_frame,
            textvariable=self.encoder_info,
            wraplength=560,
            **self._label_color_options("#333333"),
        ).grid(row=11, column=0, columnspan=4, sticky="w", pady=(5, 0))

        preview_column = ttk.Frame(main_frame)
        preview_column.grid(row=0, column=2, sticky="nsew")
        preview_column.columnconfigure(0, weight=1)
        preview_column.rowconfigure(0, weight=1)
        preview_column.rowconfigure(1, weight=1)
        self._build_motion_preview_panel(preview_column)
        self._build_framing_preview_panel(preview_column)

        # Actions and progress share a compact footer across all three columns.
        bottom_frame = ttk.Frame(outer)
        bottom_frame.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(7, 0))
        bottom_frame.columnconfigure(1, weight=1)
        action_frame = ttk.Frame(bottom_frame)
        action_frame.grid(row=0, column=0, sticky="w", padx=(0, 12))
        self.analyze_button = ttk.Button(
            action_frame,
            text="1. Analyze motion",
            command=self._start_analysis,
        )
        self.analyze_button.pack(side="left")
        self.export_button = ttk.Button(
            action_frame,
            text="2. Export stabilized video",
            command=self._start_export,
            state="disabled",
        )
        self.export_button.pack(side="left", padx=(7, 0))
        ttk.Label(
            bottom_frame,
            textvariable=self.status,
            wraplength=650,
            **self._label_color_options("#333333"),
        ).grid(row=0, column=1, sticky="ew")

        self.progress = ttk.Progressbar(
            bottom_frame, mode="determinate", maximum=100
        )
        self.progress.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(5, 0))
        ttk.Label(
            bottom_frame,
            text="Workflow: select a clip → analyze → adjust framing → review the all-frame border warning → export.",
            **self._label_color_options("#555555"),
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(3, 0))

        self._container_changed()
        self._install_responsive_label_wrapping()

    def _build_motion_preview_panel(self, parent: ttk.Frame) -> None:
        """Add a compact scrub-able grayscale feature preview in the right column."""
        panel = ttk.LabelFrame(parent, text="Motion detection preview", padding=6)
        panel.pack(fill="x", pady=(7, 0))
        panel.columnconfigure(0, weight=1)

        # Stack the image and its descriptions vertically. The former side-by-
        # side arrangement left only a few dozen pixels for text in the narrow
        # third column on MacBook displays.
        self.motion_preview_image = ttk.Label(
            panel,
            text="Run motion analysis to populate preview",
            anchor="center",
            width=1,
            justify="center",
            wraplength=180,
        )
        self.motion_preview_image.grid(
            row=0, column=0, sticky="ew", padx=0, pady=1
        )

        ttk.Label(
            panel,
            textvariable=self.motion_preview_info_text,
            justify="left",
            wraplength=180,
        ).grid(row=1, column=0, sticky="ew", pady=(3, 5))

        self.motion_preview_scale = tk.Scale(
            panel,
            variable=self.motion_preview_index,
            from_=0,
            to=0,
            orient="horizontal",
            resolution=1,
            showvalue=False,
            length=245,
            state="disabled",
            command=self._motion_preview_slider_changed,
        )
        self.motion_preview_scale.grid(row=2, column=0, sticky="ew", pady=(0, 1))

        motion_step_frame = ttk.Frame(panel)
        motion_step_frame.grid(row=3, column=0, sticky="w", pady=(0, 3))
        self.motion_preview_prev_button = ttk.Button(
            motion_step_frame,
            text="← 1 frame",
            width=11,
            state="disabled",
            command=lambda: self._step_motion_preview(-1),
        )
        self.motion_preview_prev_button.pack(side="left")
        self.motion_preview_next_button = ttk.Button(
            motion_step_frame,
            text="1 frame →",
            width=11,
            state="disabled",
            command=lambda: self._step_motion_preview(1),
        )
        self.motion_preview_next_button.pack(side="left", padx=(5, 0))

        ttk.Label(
            panel,
            text="Orange = detected  ·  Green = tracked/inlier  ·  Red = rejected match",
            **self._label_color_options("#555555"),
            wraplength=180,
        ).grid(row=4, column=0, sticky="ew", pady=(2, 0))

    def _build_framing_preview_panel(self, parent: ttk.Frame) -> None:
        """Add a scrub-able preview of the expected stabilized output framing."""
        panel = ttk.LabelFrame(parent, text="Expected output framing", padding=6)
        panel.pack(fill="x", pady=(7, 0))
        panel.columnconfigure(0, weight=1)

        self.framing_preview_image = ttk.Label(
            panel,
            text="Run motion analysis to populate preview",
            anchor="center",
            width=1,
            justify="center",
            wraplength=180,
        )
        self.framing_preview_image.grid(
            row=0, column=0, sticky="ew", padx=0, pady=1
        )
        ttk.Label(
            panel,
            textvariable=self.framing_preview_info_text,
            justify="left",
            wraplength=180,
        ).grid(row=1, column=0, sticky="ew", pady=(3, 4))
        self.framing_preview_scale = tk.Scale(
            panel,
            variable=self.framing_preview_index,
            from_=0,
            to=0,
            orient="horizontal",
            resolution=1,
            showvalue=False,
            length=260,
            state="disabled",
            command=self._framing_preview_slider_changed,
        )
        self.framing_preview_scale.grid(
            row=2, column=0, sticky="ew", pady=(0, 1)
        )
        framing_step_frame = ttk.Frame(panel)
        framing_step_frame.grid(row=3, column=0, sticky="w", pady=(0, 3))
        self.framing_preview_prev_button = ttk.Button(
            framing_step_frame,
            text="← 1 frame",
            width=11,
            state="disabled",
            command=lambda: self._step_framing_preview(-1),
        )
        self.framing_preview_prev_button.pack(side="left")
        self.framing_preview_next_button = ttk.Button(
            framing_step_frame,
            text="1 frame →",
            width=11,
            state="disabled",
            command=lambda: self._step_framing_preview(1),
        )
        self.framing_preview_next_button.pack(side="left", padx=(5, 0))
        ttk.Label(
            panel,
            text="Whole original frame is always visible. Green outline shows the expected exported frame; an outline beyond the image edge indicates possible black borders.",
            **self._label_color_options("#555555"),
            wraplength=180,
        ).grid(row=4, column=0, sticky="ew", pady=(3, 0))

    def _clear_motion_preview(self) -> None:
        """Release shared preview files and reset both preview panels."""
        if self._black_bar_refresh_job is not None:
            try:
                self.root.after_cancel(self._black_bar_refresh_job)
            except tk.TclError:
                pass
            self._black_bar_refresh_job = None
        self.black_bar_geometry = None
        self.black_bar_geometry_error = None
        old_dir = self.motion_preview_dir
        self.motion_preview_dir = None
        self.motion_preview_stats = []
        self.motion_preview_photo = None
        self.motion_preview_index.set(0)
        if old_dir is not None:
            shutil.rmtree(old_dir, ignore_errors=True)
        if self.motion_preview_scale is not None:
            self.motion_preview_scale.configure(from_=0, to=0, state="disabled")
        for button in (self.motion_preview_prev_button, self.motion_preview_next_button):
            if button is not None:
                button.configure(state="disabled")
        if self.motion_preview_image is not None:
            self.motion_preview_image.configure(image="", text="Run motion analysis to populate preview")
        self.motion_preview_info_text.set(
            "Run motion analysis to inspect detected and tracked features."
        )
        self.framing_preview_photo = None
        self.framing_preview_index.set(0)
        if self.framing_preview_scale is not None:
            self.framing_preview_scale.configure(from_=0, to=0, state="disabled")
        for button in (self.framing_preview_prev_button, self.framing_preview_next_button):
            if button is not None:
                button.configure(state="disabled")
        if self.framing_preview_image is not None:
            self.framing_preview_image.configure(
                image="", text="Run motion analysis to populate preview"
            )
        self.framing_preview_info_text.set(
            "Run motion analysis to see the full original frame with the expected export area outlined in green."
        )

    def _set_motion_preview(self, analysis: dict[str, Any]) -> None:
        """Attach the preview generated during the actual motion-analysis pass."""
        self._clear_motion_preview()
        preview_dir_value = analysis.get("preview_dir")
        preview_stats = analysis.get("preview_stats", [])
        frame_count = int(analysis.get("frame_count", 0))
        if not preview_dir_value or not preview_stats or frame_count <= 0:
            self.motion_preview_info_text.set(
                "Feature preview unavailable; motion analysis itself completed."
            )
            return

        preview_dir = Path(preview_dir_value)
        first_preview = preview_dir / "frame_00000000.jpg"
        if not first_preview.is_file():
            self.motion_preview_info_text.set(
                "Feature preview files were not found; motion analysis itself completed."
            )
            return

        self.motion_preview_dir = preview_dir
        self.motion_preview_stats = list(preview_stats)
        max_index = min(frame_count, len(self.motion_preview_stats)) - 1
        self.motion_preview_scale.configure(
            from_=0, to=max(0, max_index), state="normal"
        )
        for button in (self.motion_preview_prev_button, self.motion_preview_next_button):
            if button is not None:
                button.configure(state="normal")
        self.motion_preview_scale.set(0)
        self.motion_preview_index.set(0)
        self._show_motion_preview_frame(0)
        self._set_framing_preview(analysis)

    def _motion_preview_slider_changed(self, value: str) -> None:
        try:
            frame_index = int(float(value))
        except (TypeError, ValueError):
            return
        self._show_motion_preview_frame(frame_index)

    def _step_motion_preview(self, delta: int) -> None:
        """Move the tracking preview exactly one frame backward/forward."""
        if self.motion_preview_scale is None or not self.motion_preview_stats:
            return
        current = int(self.motion_preview_index.get())
        maximum = len(self.motion_preview_stats) - 1
        next_index = max(0, min(maximum, current + int(delta)))
        if next_index == current:
            return
        self.motion_preview_scale.set(next_index)
        self._show_motion_preview_frame(next_index)

    def _show_motion_preview_frame(self, frame_index: int) -> None:
        """Load and display one cached preview without re-running detection."""
        if self.motion_preview_dir is None or self.motion_preview_image is None:
            return
        if not self.motion_preview_stats:
            return
        frame_index = max(0, min(frame_index, len(self.motion_preview_stats) - 1))
        preview_path = self.motion_preview_dir / f"frame_{frame_index:08d}.jpg"
        preview_bgr = cv2.imread(str(preview_path), cv2.IMREAD_COLOR)
        if preview_bgr is None:
            self.motion_preview_info_text.set(
                f"Could not read preview for frame {frame_index + 1:,}."
            )
            return

        ok, png_data = cv2.imencode(".png", preview_bgr)
        if not ok:
            self.motion_preview_info_text.set("Could not prepare the selected preview image.")
            return
        encoded = base64.b64encode(png_data.tobytes()).decode("ascii")
        try:
            photo = tk.PhotoImage(data=encoded, format="png")
        except tk.TclError as exc:
            self.motion_preview_info_text.set(f"Preview display error: {exc}")
            return

        self.motion_preview_photo = photo  # Keep a strong reference for Tk.
        self.motion_preview_image.configure(image=photo, text="")
        self.motion_preview_index.set(frame_index)
        stats = self.motion_preview_stats[frame_index]
        self.motion_preview_info_text.set(
            f"Frame {frame_index + 1:,} / {len(self.motion_preview_stats):,}\n"
            f"Detected: {stats.get('detected', 0):,}\n"
            f"Tracked: {stats.get('tracked', 0):,}  ·  "
            f"Inliers: {stats.get('inliers', 0):,}  ·  "
            f"Rejected: {stats.get('outliers', 0):,}"
        )

    def _set_framing_preview(self, analysis: dict[str, Any]) -> None:
        """Attach the source-frame cache used to render expected output framing."""
        if (
            self.motion_preview_dir is None
            or not analysis.get("framing_preview_available", False)
            or self.framing_preview_scale is None
        ):
            self.framing_preview_info_text.set(
                "Output-framing preview unavailable; stabilization and export remain available."
            )
            return
        first_frame = self.motion_preview_dir / "framing_frame_00000000.jpg"
        if not first_frame.is_file():
            self.framing_preview_info_text.set(
                "Cached source frames for the framing preview were not found."
            )
            return
        frame_count = int(analysis.get("frame_count", 0))
        self.framing_preview_scale.configure(
            from_=0, to=max(0, frame_count - 1), state="normal"
        )
        for button in (self.framing_preview_prev_button, self.framing_preview_next_button):
            if button is not None:
                button.configure(state="normal")
        self.framing_preview_scale.set(0)
        self.framing_preview_index.set(0)
        self._show_framing_preview_frame(0)

    def _framing_preview_slider_changed(self, value: str) -> None:
        try:
            frame_index = int(float(value))
        except (TypeError, ValueError):
            return
        self._show_framing_preview_frame(frame_index)

    def _step_framing_preview(self, delta: int) -> None:
        """Move the output-framing preview exactly one frame backward/forward."""
        if self.framing_preview_scale is None or self.analysis is None:
            return
        frame_count = int(self.analysis.get("frame_count", 0))
        if frame_count <= 0:
            return
        current = int(self.framing_preview_index.get())
        next_index = max(0, min(frame_count - 1, current + int(delta)))
        if next_index == current:
            return
        self.framing_preview_scale.set(next_index)
        self._show_framing_preview_frame(next_index)

    def _refresh_framing_preview(self) -> None:
        """Re-render the selected thumbnail when current framing controls change."""
        if self.analysis is None or self.framing_preview_image is None:
            return
        self._show_framing_preview_frame(int(self.framing_preview_index.get()))

    def _show_framing_preview_frame(self, frame_index: int) -> None:
        """Show the complete original frame with the export area outlined in green.

        The green quadrilateral is the inverse-mapped output canvas: it shows
        exactly which region of this original frame contributes to the exported
        frame after stabilization, crop, zoom and manual X/Y translation.
        The displayed source image itself is never warped or cropped.
        """
        if self.analysis is None or self.motion_preview_dir is None:
            return
        frame_count = int(self.analysis.get("frame_count", 0))
        if frame_count <= 0:
            return
        frame_index = max(0, min(frame_index, frame_count - 1))
        source_path = self.motion_preview_dir / f"framing_frame_{frame_index:08d}.jpg"
        source_preview = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if source_preview is None:
            self.framing_preview_info_text.set(
                f"Could not read framing preview for frame {frame_index + 1:,}."
            )
            return

        preview_height, preview_width = source_preview.shape[:2]
        full_width = int(self.analysis["width"])
        full_height = int(self.analysis["height"])
        zoom_factor = total_zoom_factor(
            float(self.crop_percent.get()), float(self.zoom_percent.get())
        )
        matrix = make_transform_matrices(
            self.analysis["corrections"][frame_index:frame_index + 1],
            full_width,
            full_height,
            zoom_factor,
        )[0]
        # Keep this exactly aligned with the manual translations applied at export.
        matrix[0, 2] += float(self.shift_x.get())
        matrix[1, 2] += float(self.shift_y.get())

        # Invert the forward export transform to locate the output canvas on the
        # original image.  This produces a quadrilateral when stabilization
        # includes rotation, rather than an inaccurate axis-aligned rectangle.
        source_corners = output_frame_corners_in_source(
            matrix, full_width, full_height
        )
        scale_x = preview_width / float(full_width)
        scale_y = preview_height / float(full_height)
        preview_corners = source_corners.copy()
        preview_corners[:, 0] *= scale_x
        preview_corners[:, 1] *= scale_y
        polygon = np.rint(preview_corners).astype(np.int32).reshape((-1, 1, 2))

        # The cached preview is the whole original source frame.  Only draw the
        # expected exported-frame boundary; never warp/crop this displayed image.
        preview_canvas = source_preview.copy()
        cv2.rectangle(
            preview_canvas, (0, 0), (preview_width - 1, preview_height - 1),
            (165, 165, 165), 1, cv2.LINE_AA,
        )
        line_thickness = max(2, int(round(min(preview_width, preview_height) / 100.0)))
        cv2.polylines(
            preview_canvas, [polygon], isClosed=True, color=(0, 255, 0),
            thickness=line_thickness, lineType=cv2.LINE_AA,
        )
        for point in polygon.reshape(-1, 2):
            cv2.circle(
                preview_canvas, tuple(int(v) for v in point),
                max(2, line_thickness + 1), (0, 255, 0), -1, cv2.LINE_AA,
            )

        ok, png_data = cv2.imencode(".png", preview_canvas)
        if not ok:
            self.framing_preview_info_text.set(
                "Could not prepare the selected framing preview image."
            )
            return
        encoded = base64.b64encode(png_data.tobytes()).decode("ascii")
        try:
            photo = tk.PhotoImage(data=encoded, format="png")
        except tk.TclError as exc:
            self.framing_preview_info_text.set(f"Framing preview display error: {exc}")
            return

        self.framing_preview_photo = photo
        if self.framing_preview_image is not None:
            self.framing_preview_image.configure(image=photo, text="")
        self.framing_preview_index.set(frame_index)

        x_shift = int(self.shift_x.get())
        y_shift = int(self.shift_y.get())
        # A mapped output corner outside the source indicates that some part of
        # the exported canvas will be filled by the configured border color.
        geometry_tolerance = 1e-5
        outside_source = bool(
            np.any(source_corners[:, 0] < -geometry_tolerance)
            or np.any(source_corners[:, 0] > full_width - 1 + geometry_tolerance)
            or np.any(source_corners[:, 1] < -geometry_tolerance)
            or np.any(source_corners[:, 1] > full_height - 1 + geometry_tolerance)
        )
        safe_note = (
            "This frame's output boundary extends beyond the source; border fill is expected."
            if outside_source
            else "This frame's output boundary is fully inside the source."
        )
        self.framing_preview_info_text.set(
            f"Frame {frame_index + 1:,} / {frame_count:,}\n"
            f"X: {x_shift:+,} px  ·  Y: {y_shift:+,} px\n"
            f"Crop: {self.crop_percent.get():g}%  ·  Zoom: {self.zoom_percent.get():g}%\n"
            f"Green outline = expected exported frame\n{safe_note}"
        )

    def _on_close(self) -> None:
        """Remove the temporary motion-preview cache before closing the GUI."""
        self._clear_motion_preview()
        self.root.destroy()

    def _set_busy(self, busy: bool, status_text: str | None = None) -> None:
        self.busy = busy
        state = "disabled" if busy else "normal"
        if self.analyze_button is not None:
            self.analyze_button.configure(state=state)
        if self.export_button is not None:
            export_state = (
                "normal"
                if (not busy and self.analysis is not None and self._analysis_matches_controls())
                else "disabled"
            )
            self.export_button.configure(state=export_state)
        if self.limits_button is not None:
            limits_state = "normal" if (not busy and self.analysis is not None) else "disabled"
            self.limits_button.configure(state=limits_state)
        if status_text:
            self.status.set(status_text)

    def _smoothing_scale_changed(self) -> None:
        self.smoothing_radius_text.set(str(int(self.smoothing_radius.get())))
        self._mark_analysis_stale()

    def _stabilization_mode_changed(self, _event: Any = None) -> None:
        self._update_stabilization_mode_controls()
        self._mark_analysis_stale()

    def _update_stabilization_mode_controls(self) -> None:
        """Smoothing radius only affects the smooth-stabilization mode."""
        enabled = self.stabilization_mode.get() == "Smooth stabilization"
        if self.smoothing_scale is not None:
            self.smoothing_scale.configure(state="normal" if enabled else "disabled")
        if self.smoothing_entry is not None:
            self.smoothing_entry.configure(state="normal" if enabled else "disabled")

    def _commit_smoothing_radius(self, _event: Any = None) -> None:
        raw = self.smoothing_radius_text.get().strip()
        try:
            radius = int(raw)
        except ValueError:
            messagebox.showwarning(
                "Invalid smoothing radius",
                "Enter a whole number between 1 and 60 frames.",
            )
            self.smoothing_radius_text.set(str(self.smoothing_radius.get()))
            return
        if not 1 <= radius <= 60:
            messagebox.showwarning(
                "Smoothing radius out of range",
                "Smoothing radius must be between 1 and 60 frames.",
            )
            self.smoothing_radius_text.set(str(self.smoothing_radius.get()))
            return
        changed = radius != int(self.smoothing_radius.get())
        self.smoothing_radius.set(radius)
        self.smoothing_radius_text.set(str(radius))
        if changed:
            self._mark_analysis_stale()

    def _shift_scale_changed(self, axis: str) -> None:
        if axis == "x":
            self.shift_x_text.set(str(int(self.shift_x.get())))
        else:
            self.shift_y_text.set(str(int(self.shift_y.get())))
        self._update_shift_warning()
        self._refresh_framing_preview()

    def _commit_shift_entry(self, axis: str) -> None:
        variable = self.shift_x_text if axis == "x" else self.shift_y_text
        current = self.shift_x if axis == "x" else self.shift_y
        raw = variable.get().strip()
        try:
            value = int(raw)
        except ValueError:
            messagebox.showwarning("Invalid position", "Enter a whole number of pixels.")
            variable.set(str(current.get()))
            return

        if self.analysis is not None:
            dimension = int(self.analysis["width"] if axis == "x" else self.analysis["height"])
            limit = max(1, dimension // 2)
            if not -limit <= value <= limit:
                messagebox.showwarning(
                    "Position out of range",
                    f"The {axis.upper()} shift must be between {-limit} and +{limit} pixels (the full frame span).",
                )
                variable.set(str(current.get()))
                return
        current.set(value)
        variable.set(str(value))
        self._update_shift_warning()
        self._refresh_framing_preview()

    def _rebuild_black_bar_geometry(self) -> None:
        """Rebuild cached exact frame geometry for the current crop and zoom."""
        self._black_bar_refresh_job = None
        if self.analysis is None:
            self.black_bar_geometry = None
            self.black_bar_geometry_error = None
            return
        self.black_bar_geometry_error = None
        try:
            scale = total_zoom_factor(
                float(self.crop_percent.get()), float(self.zoom_percent.get())
            )
            matrices = make_transform_matrices(
                self.analysis["corrections"],
                int(self.analysis["width"]),
                int(self.analysis["height"]),
                scale,
            )
            self.black_bar_geometry = prepare_black_bar_geometry(
                matrices, int(self.analysis["width"]), int(self.analysis["height"])
            )
            self.limits_dirty = False
            self.shift_limit_text.set(
                "Exact geometry check evaluates the selected X/Y shift across every analyzed frame."
            )
        except Exception as exc:
            self.black_bar_geometry = None
            self.black_bar_geometry_error = str(exc)
            self.shift_limit_text.set(f"Could not calculate frame geometry: {exc}")
        self._update_shift_warning()

    def _update_shift_warning(self) -> None:
        if self.analysis is None:
            self.shift_warning_text.set("Analyze a clip to evaluate black-bar risk.")
            return
        if not self._analysis_matches_controls():
            self.shift_warning_text.set("Tracking settings changed. Re-analyze to evaluate the current stabilization transforms.")
            return
        if self.black_bar_geometry is None:
            if self.black_bar_geometry_error:
                self.shift_warning_text.set(f"Black-bar check unavailable: {self.black_bar_geometry_error}")
            else:
                self.shift_warning_text.set("Updating exact all-frame black-bar check…")
            return

        result = evaluate_black_bar_risk(
            self.black_bar_geometry,
            int(self.analysis["width"]),
            int(self.analysis["height"]),
            float(self.shift_x.get()),
            float(self.shift_y.get()),
        )
        if not result["has_black_bars"]:
            self.shift_warning_text.set(
                f"No black borders expected: selected X/Y position fully covers all {result['frame_count']:,} frames."
            )
        else:
            first_bad = int(result["first_bad_frame"]) + 1
            self.shift_warning_text.set(
                f"⚠ Border fill expected in {result['bad_frame_count']:,} of "
                f"{result['frame_count']:,} frames (first affected: {first_bad:,}; "
                f"maximum geometric overflow: {result['max_overflow_px']:.2f} px). Export is still allowed."
            )

    def _choose_input(self) -> None:
        path = filedialog.askopenfilename(
            title="Select a video",
            filetypes=[
                ("Video files", "*.mp4 *.mkv *.avi *.mov *.m4v *.webm *.wmv *.mpeg *.mpg"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return

        self.input_path.set(path)
        self._clear_motion_preview()
        self.analysis = None
        self.shift_bounds = None
        self.black_bar_geometry = None
        self.black_bar_geometry_error = None
        self.limits_dirty = False
        self.export_button.configure(state="disabled")
        self.limits_button.configure(state="disabled")
        self.shift_x_scale.configure(state="disabled")
        self.shift_y_scale.configure(state="disabled")
        self.shift_x_entry.configure(state="disabled")
        self.shift_y_entry.configure(state="disabled")
        self.shift_limit_text.set("Analyze the clip to enable exact all-frame black-bar checking.")
        self.shift_warning_text.set("Analyze a clip to evaluate black-bar risk.")

        capture = cv2.VideoCapture(path)
        if not capture.isOpened():
            self.video_info.set("Could not read video properties with OpenCV.")
            capture.release()
            return
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        try:
            summary = probe_video_stream_summary(path)
            rate = _fraction_or_none(summary.get("r_frame_rate"))
            fps = float(rate) if rate else 0.0
            frame_count_text = summary.get("nb_frames")
            frame_count = int(frame_count_text) if frame_count_text not in (None, "N/A") else 0
            duration_text = summary.get("duration")
            duration = float(duration_text) if duration_text not in (None, "N/A") else 0.0
            self.video_info.set(
                f"{width} × {height} px   |   {fps:.3f} fps nominal   |   "
                f"{frame_count:,} frames   |   {duration:.2f} seconds · timing verified during analysis"
            )
        except Exception as exc:
            self.video_info.set(f"{width} × {height} px   |   FFprobe summary unavailable: {exc}")
            return

        ext = CONTAINERS[self.container.get()]
        default_output = str(Path(path).with_name(Path(path).stem + "_stabilized" + ext))
        self.output_path.set(default_output)
        self.status.set("Clip loaded. Choose tracking settings and analyze motion.")

    def _choose_output(self) -> None:
        initial = self.output_path.get() or "stabilized" + CONTAINERS[self.container.get()]
        path = filedialog.asksaveasfilename(
            title="Save stabilized video as",
            defaultextension=CONTAINERS[self.container.get()],
            initialfile=Path(initial).name,
            filetypes=[(self.container.get() + " video", "*" + CONTAINERS[self.container.get()]), ("All files", "*.*")],
        )
        if path:
            self.output_path.set(path)

    def _available_audio_codec_labels(self) -> tuple[str, ...]:
        """Only offer audio encoders actually present in the selected FFmpeg."""
        selected_container = self.container.get()
        return tuple(
            label
            for label, (encoder_name, _bitrate) in AUDIO_CODECS[selected_container].items()
            if encoder_name in self.audio_encoder_names
        )

    def _container_changed(self, _event: Any = None) -> None:
        selected_container = self.container.get()
        audio_names = self._available_audio_codec_labels()
        self.audio_codec_box.configure(values=audio_names)
        if self.audio_codec.get() not in audio_names:
            self.audio_codec.set(audio_names[0] if audio_names else "")
        self._update_audio_controls()

        if self.input_path.get():
            current_output = self.output_path.get()
            if current_output:
                self.output_path.set(str(Path(current_output).with_suffix(CONTAINERS[selected_container])))
        self._refresh_codec_choices()

    def _available_codec_labels(self) -> tuple[str, ...]:
        container = self.container.get()
        if self.encoding_backend.get() == "Vulkan Video (GPU)":
            if container in ("MP4", "MKV") and "av1_vulkan" in self.vulkan_capabilities:
                return ("AV1 (av1)",)
            return ()

        available: list[str] = []
        for label in VIDEO_CODECS[container]:
            encoder = CPU_ENCODER_BY_CODEC.get(label)
            if encoder and encoder in self.cpu_encoder_names:
                available.append(label)
        return tuple(available)

    def _refresh_codec_choices(self) -> None:
        """Only offer encoders actually present in FFmpeg for this backend/container."""
        choices = self._available_codec_labels()
        self.video_codec_box.configure(values=choices)
        if self.video_codec.get() not in choices:
            self.video_codec.set(choices[0] if choices else "")
        self.video_codec_box.configure(state="readonly" if choices else "disabled")
        if not choices:
            if self.encoding_backend.get() == "Vulkan Video (GPU)":
                self.vulkan_status.set(
                    "No tested Vulkan AV1 encoder is currently available for this container. "
                    "Run Test Vulkan, or switch to CPU encoding."
                )
            elif not self.cpu_encoder_names:
                self.encoder_info.set("No supported FFmpeg video encoders were found. Check the FFmpeg installation.")
            else:
                self.encoder_info.set(f"No available CPU video encoder was found for {self.container.get()}.")
        self._update_encoding_controls()
        self._refresh_quality_controls(reset_on_codec_change=True)
        self._update_encoder_selection_text()

    def _refresh_vulkan_detection(self) -> None:
        """Run Vulkan Video capability tests in a background thread."""
        if self.vulkan_test_running or self.busy:
            return
        if find_external_tool("ffmpeg") is None:
            self.vulkan_status.set("FFmpeg not found. Install it and ensure ffmpeg is on PATH.")
            return
        self.vulkan_test_running = True
        self.vulkan_status.set("Testing AV1 Vulkan using the OpenCV raw-frame upload path…")
        if hasattr(self, "vulkan_test_button"):
            self.vulkan_test_button.configure(state="disabled")

        def probe_worker() -> None:
            result = detect_vulkan_video_encoders()
            self.events.put(("vulkan_detection_done", result))

        threading.Thread(target=probe_worker, daemon=True).start()

    def _backend_changed(self, _event: Any = None) -> None:
        self._refresh_codec_choices()

    def _encoding_selection_changed(self, _event: Any = None) -> None:
        self._refresh_quality_controls(reset_on_codec_change=True)
        self._update_encoding_controls()
        self._update_encoder_selection_text()

    def _quality_spec(self) -> dict[str, Any]:
        return quality_control_spec(self.encoding_backend.get(), self.video_codec.get())

    def _refresh_quality_controls(self, reset_on_codec_change: bool = False) -> None:
        if self.quality_scale is None:
            return
        signature = (self.encoding_backend.get(), self.video_codec.get())
        spec = self._quality_spec()
        if reset_on_codec_change and signature != self._quality_signature:
            self.quality_value.set(int(spec["default"]))
            self._quality_signature = signature
        value = int(self.quality_value.get())
        value = max(int(spec["minimum"]), min(int(spec["maximum"]), value))
        self.quality_value.set(value)
        self.quality_label_text.set(str(spec["label"]))
        enabled = spec["kind"] != "lossless" and bool(self.video_codec.get())
        self.quality_scale.configure(
            from_=int(spec["minimum"]),
            to=max(int(spec["maximum"]), int(spec["minimum"]) + 1),
            state="normal" if enabled else "disabled",
        )
        if self.quality_value_entry is not None:
            self.quality_value_entry.configure(state="normal" if enabled else "disabled")
        self._quality_scale_changed()

    def _quality_scale_changed(self) -> None:
        spec = self._quality_spec()
        value = int(self.quality_value.get())
        self.quality_value_text.set(str(value) if spec["kind"] != "lossless" else "—")
        self.quality_description_text.set(
            quality_assessment(spec["kind"], value, str(spec["encoder"]))
        )
        self._update_encoder_selection_text()

    def _commit_quality_value(self, _event: Any = None) -> None:
        spec = self._quality_spec()
        if spec["kind"] == "lossless":
            return
        raw = self.quality_value_text.get().strip()
        try:
            value = int(raw)
        except ValueError:
            messagebox.showwarning("Invalid quality value", "Enter a whole-number quality value within the slider's range.")
            self.quality_value_text.set(str(self.quality_value.get()))
            return
        minimum, maximum = int(spec["minimum"]), int(spec["maximum"])
        if not minimum <= value <= maximum:
            messagebox.showwarning(
                "Quality value out of range",
                f"{spec['label']} must be between {minimum} and {maximum}.",
            )
            self.quality_value_text.set(str(self.quality_value.get()))
            return
        self.quality_value.set(value)
        self._quality_scale_changed()

    def _update_encoder_selection_text(self) -> None:
        """Show the selected FFmpeg encoder and its active quality scale."""
        codec = self.video_codec.get()
        if not codec:
            return
        backend = self.encoding_backend.get()
        spec = self._quality_spec()
        if backend == "Vulkan Video (GPU)":
            encoder = VULKAN_ENCODER_BY_CODEC.get(codec)
            info = self.vulkan_capabilities.get(encoder or "", {})
            supported = info.get("supported_speed_presets", [])
            speed_note = f"tested speeds: {', '.join(supported)}" if supported else "run Test Vulkan to validate"
            value_note = "lossless" if spec["kind"] == "lossless" else f"QP {self.quality_value.get()}"
            self.encoder_info.set(
                f"SELECTED: FFmpeg Vulkan Video GPU · {encoder} · {value_note} · "
                f"speed={self.speed_preset.get()} ({speed_note})."
            )
        else:
            encoder = CPU_ENCODER_BY_CODEC.get(codec, "unknown codec")
            if spec["kind"] == "lossless":
                quality_note = "FFV1 lossless"
            elif spec["kind"] == "crf":
                quality_note = f"CRF {self.quality_value.get()}"
            else:
                quality_note = f"qscale {self.quality_value.get()}"
            speed_note = "speed setting not applicable to MJPEG" if encoder == "mjpeg" else f"speed={self.speed_preset.get()}"
            self.encoder_info.set(
                f"SELECTED: FFmpeg CPU software encoder · {encoder} · "
                f"{quality_note} · {speed_note}"
            )

    def _update_encoding_controls(self) -> None:
        if self.encoding_backend.get() == "Vulkan Video (GPU)":
            info = self.vulkan_capabilities.get("av1_vulkan", {})
            supported = info.get("supported_speed_presets", [])
            if supported:
                self.speed_box.configure(values=tuple(supported), state="readonly")
                if self.speed_preset.get() not in supported:
                    self.speed_preset.set(supported[0])
            else:
                self.speed_box.configure(values=SPEED_PRESETS, state="readonly")
        else:
            self.speed_box.configure(values=SPEED_PRESETS, state="readonly")

    def _update_audio_controls(self) -> None:
        keep = self.keep_audio.get()
        reencode = self.reencode_audio.get()
        self.reencode_audio.set(bool(keep and reencode))
        available_audio = self._available_audio_codec_labels()
        if self.audio_codec.get() not in available_audio:
            self.audio_codec.set(available_audio[0] if available_audio else "")
        self.audio_codec_box.configure(
            values=available_audio,
            state="readonly" if keep and reencode and available_audio else "disabled",
        )

    def _mark_analysis_stale(self, _event: Any = None) -> None:
        if self.analysis is not None:
            self.black_bar_geometry = None
            self.black_bar_geometry_error = None
            self.status.set("Tracking settings changed. Re-analyze before exporting.")
            self._update_shift_warning()
            if self.export_button is not None:
                self.export_button.configure(state="disabled")
            self._clear_motion_preview()

    def _mark_limits_stale(self) -> None:
        """Schedule a fresh exact geometry check after crop/zoom changes.

        Crop and zoom are output-framing controls; they do not invalidate the
        feature analysis or require a separate manual safe-range calculation.
        A short debounce keeps dragging the sliders responsive on long clips.
        """
        if self.analysis is None:
            return
        self.black_bar_geometry = None
        self.black_bar_geometry_error = None
        self.shift_limit_text.set("Updating exact all-frame border geometry…")
        if self._black_bar_refresh_job is not None:
            try:
                self.root.after_cancel(self._black_bar_refresh_job)
            except tk.TclError:
                pass
        self._black_bar_refresh_job = self.root.after(100, self._rebuild_black_bar_geometry)
        self._update_shift_warning()
        self._refresh_framing_preview()

    def _analysis_matches_controls(self) -> bool:
        if self.analysis is None:
            return False
        return (
            self.analysis["algorithm"] == self.algorithm.get()
            and self.analysis["smoothing_radius"] == int(self.smoothing_radius.get())
            and self.analysis.get("stabilization_mode", "Smooth stabilization") == self.stabilization_mode.get()
        )

    def _start_analysis(self) -> None:
        input_path = self.input_path.get().strip()
        if not input_path or not Path(input_path).is_file():
            messagebox.showerror("No input video", "Choose a readable input video first.")
            return
        if self.busy:
            return

        algorithm = self.algorithm.get()
        radius = int(self.smoothing_radius.get())
        stabilization_mode = self.stabilization_mode.get()
        crop_snapshot = float(self.crop_percent.get())
        zoom_snapshot = float(self.zoom_percent.get())
        self._clear_motion_preview()
        self.analysis = None
        self.shift_bounds = None
        self.black_bar_geometry = None
        self.black_bar_geometry_error = None
        self.limits_dirty = False
        self.export_button.configure(state="disabled")
        self.limits_button.configure(state="disabled")
        self.shift_x_scale.configure(state="disabled")
        self.shift_y_scale.configure(state="disabled")
        self.shift_x_entry.configure(state="disabled")
        self.shift_y_entry.configure(state="disabled")
        self.progress.configure(value=0, maximum=100)
        self._set_busy(True, "Analyzing motion. Longer clips can take a while…")

        def worker() -> None:
            try:
                result = analyze_video(
                    input_path,
                    algorithm,
                    radius,
                    stabilization_mode,
                    lambda current, total: self.events.put(("progress", (current, total, "Analyzing motion"))),
                )
                result["crop_at_analysis"] = crop_snapshot
                result["zoom_at_analysis"] = zoom_snapshot
                # Black-border geometry is rebuilt from the final current framing
                # controls when the UI receives this result. No conservative
                # inscribed safe-shift rectangle is used for warnings.
                self.events.put(("analysis_done", (result, None)))
            except Exception as exc:
                self.events.put(("error", ("Analysis failed", str(exc), traceback.format_exc())))

        threading.Thread(target=worker, daemon=True).start()

    def _recalculate_limits(self) -> None:
        """Manually refresh the same exact all-frame black-border check."""
        if self.analysis is None or self.busy:
            return
        self._rebuild_black_bar_geometry()
        self.status.set("Exact all-frame black-border check refreshed.")

    def _apply_shift_bounds(self, _bounds: dict[str, float] | None = None) -> None:
        """Enable full-range X/Y controls and initialize exact border checking."""
        self.shift_bounds = None  # the old conservative rectangle is no longer authoritative
        self.limits_dirty = False
        if self.analysis is None:
            return
        width = int(self.analysis["width"])
        height = int(self.analysis["height"])
        x_limit = max(1, width // 2)
        y_limit = max(1, height // 2)
        self.shift_x_scale.configure(from_=-x_limit, to=x_limit, state="normal")
        self.shift_y_scale.configure(from_=-y_limit, to=y_limit, state="normal")
        self.shift_x_entry.configure(state="normal")
        self.shift_y_entry.configure(state="normal")
        self.shift_x.set(max(-x_limit, min(x_limit, int(self.shift_x.get()))))
        self.shift_y.set(max(-y_limit, min(y_limit, int(self.shift_y.get()))))
        self.shift_x_text.set(str(int(self.shift_x.get())))
        self.shift_y_text.set(str(int(self.shift_y.get())))
        self._rebuild_black_bar_geometry()
        self._refresh_framing_preview()

    def _start_export(self) -> None:
        if self.busy:
            return
        if not self._analysis_matches_controls():
            messagebox.showwarning("Analyze first", "Analyze the clip again after changing tracking settings.")
            return
        input_path = self.input_path.get().strip()
        output_path = self.output_path.get().strip()
        if not input_path or not Path(input_path).is_file():
            messagebox.showerror("Missing input", "Choose a valid input video.")
            return
        if not output_path:
            messagebox.showerror("Missing output", "Choose an output file.")
            return
        ffmpeg_path = find_external_tool("ffmpeg")
        if ffmpeg_path is None:
            messagebox.showerror(
                "FFmpeg not found",
                "FFmpeg is required for every video export. Install FFmpeg and make sure ffmpeg is on PATH.",
            )
            return

        if not self.video_codec.get() or self.video_codec.get() not in self._available_codec_labels():
            messagebox.showerror(
                "No available video codec",
                "The selected backend has no available encoder for this container. Choose another container/backend or install the required FFmpeg encoder.",
            )
            return

        if self.encoding_backend.get() == "CPU (software)":
            required_encoder = CPU_ENCODER_BY_CODEC.get(self.video_codec.get())
            available_encoders = _parse_ffmpeg_encoder_names(_ffmpeg_encoder_listing(ffmpeg_path))
            if not required_encoder or required_encoder not in available_encoders:
                messagebox.showerror(
                    "FFmpeg encoder unavailable",
                    f"This FFmpeg build does not expose the selected video encoder "
                    f"({required_encoder or self.video_codec.get()}). Choose another codec or install an FFmpeg build that includes it.",
                )
                return

        if self.keep_audio.get() and self.reencode_audio.get():
            selected_audio = self.audio_codec.get()
            audio_spec = AUDIO_CODECS[self.container.get()].get(selected_audio)
            if not audio_spec:
                messagebox.showerror(
                    "Audio encoder unavailable",
                    "The selected container has no supported audio encoder choice. "
                    "Choose audio copying or another available audio codec.",
                )
                return
            required_audio_encoder = audio_spec[0]
            current_audio_encoders = _parse_ffmpeg_audio_encoder_names(
                _ffmpeg_encoder_listing(ffmpeg_path)
            )
            if required_audio_encoder not in current_audio_encoders:
                messagebox.showerror(
                    "FFmpeg audio encoder unavailable",
                    f"Your FFmpeg build does not include '{required_audio_encoder}'. "
                    "MP3 re-encoding specifically requires an FFmpeg build compiled "
                    "with libmp3lame. You can copy the original audio or select an "
                    "available audio encoder.",
                )
                return

        output = Path(output_path).expanduser().resolve()
        source = Path(input_path).expanduser().resolve()
        if output == source:
            messagebox.showerror("Invalid output", "The output file must be different from the input file.")
            return
        if output.suffix.lower() != CONTAINERS[self.container.get()]:
            messagebox.showerror(
                "Output extension mismatch",
                f"The selected container is {self.container.get()}; the output filename should end in {CONTAINERS[self.container.get()]}.",
            )
            return
        if output.exists() and not messagebox.askyesno(
            "Overwrite file?", f"The file already exists:\n{output}\n\nReplace it?"
        ):
            return

        if self.encoding_backend.get() == "Vulkan Video (GPU)":
            if self.video_codec.get() not in VULKAN_ENCODER_BY_CODEC:
                messagebox.showerror(
                    "Select AV1 for Vulkan",
                    "The Vulkan path now matches your known-working FFmpeg command: av1_vulkan. "
                    "Choose MP4 or MKV, then select AV1 (av1), or switch to CPU encoding.",
                )
                return
            if self.container.get() not in ("MP4", "MKV"):
                messagebox.showerror("AV1 container", "Vulkan AV1 export is configured for MP4 or MKV.")
                return
            vulkan_info = self.vulkan_capabilities.get("av1_vulkan", {})
            supported_speeds = vulkan_info.get("supported_speed_presets", [])
            if self.speed_preset.get() not in supported_speeds:
                messagebox.showerror(
                    "Vulkan speed level not tested",
                    "The selected Vulkan speed level has not passed a real encode test on this device. "
                    "Press Test Vulkan and choose one of the reported supported speed modes.",
                )
                return
        if self.video_codec.get() == "FFV1 lossless" and self.container.get() not in ("MKV", "AVI"):
            messagebox.showerror(
                "FFV1 container",
                "Choose MKV (recommended) or AVI for FFV1 lossless output.",
            )
            return

        x_shift = int(self.shift_x.get())
        y_shift = int(self.shift_y.get())
        x_limit = max(1, int(self.analysis["width"]) // 2)
        y_limit = max(1, int(self.analysis["height"]) // 2)
        if not (
            -x_limit <= x_shift <= x_limit
            and -y_limit <= y_shift <= y_limit
        ):
            messagebox.showerror("Position out of range", "Position adjustment must remain within the full-frame travel range.")
            return
        if self.black_bar_geometry is None and self._analysis_matches_controls():
            self._rebuild_black_bar_geometry()
        self._update_shift_warning()

        quality_spec = self._quality_spec()
        quality_value = int(self.quality_value.get())
        if quality_spec["kind"] != "lossless" and not (
            int(quality_spec["minimum"]) <= quality_value <= int(quality_spec["maximum"])
        ):
            messagebox.showerror(
                "Invalid quality value",
                f"{quality_spec['label']} must be between {quality_spec['minimum']} and {quality_spec['maximum']}.",
            )
            return

        codec_name = self.video_codec.get()
        selected_vulkan_encoder = VULKAN_ENCODER_BY_CODEC.get(codec_name)
        settings = {
            "input_path": str(source),
            "output_path": str(output),
            "corrections": self.analysis["corrections"],
            "width": self.analysis["width"],
            "height": self.analysis["height"],
            "fps": self.analysis["fps"],
            "fps_rational": self.analysis["fps_rational"],
            "timing": dict(self.analysis["timing"]),
            "crop": float(self.crop_percent.get()),
            "zoom": float(self.zoom_percent.get()),
            "shift_x": x_shift,
            "shift_y": y_shift,
            "container": self.container.get(),
            "codec_name": codec_name,
            "quality_value": quality_value,
            "speed_preset": self.speed_preset.get(),
            "encoding_backend": self.encoding_backend.get(),
            "keep_audio": self.keep_audio.get(),
            "reencode_audio": self.reencode_audio.get(),
            "audio_codec_name": self.audio_codec.get(),
            "vulkan_encoder_info": dict(self.vulkan_capabilities.get(selected_vulkan_encoder, {}))
            if selected_vulkan_encoder and selected_vulkan_encoder in self.vulkan_capabilities else None,
        }

        backend_text = settings["encoding_backend"]
        self._set_busy(True, f"Exporting with FFmpeg · {backend_text}…")
        self.progress.configure(value=0, maximum=max(1, len(settings["corrections"])))

        def worker() -> None:
            temp_video_path: str | None = None
            mux_temp_path: str | None = None
            frame_temp_dir: str | None = None
            encoder_process: subprocess.Popen[bytes] | None = None
            encoder_log: Any = None
            capture: cv2.VideoCapture | None = None
            try:
                output_path_string = settings["output_path"]
                output_directory = str(Path(output_path_string).parent)
                descriptor, temp_video_path = tempfile.mkstemp(
                    prefix=".stabilizer_video_",
                    suffix=Path(output_path_string).suffix,
                    dir=output_directory,
                )
                os.close(descriptor)
                os.unlink(temp_video_path)

                vulkan_info = settings["vulkan_encoder_info"]
                encoder_env = os.environ.copy()
                if settings["encoding_backend"] == "Vulkan Video (GPU)":
                    selected_encoder_name = VULKAN_ENCODER_BY_CODEC[settings["codec_name"]]
                    if not vulkan_info:
                        self.events.put(("encoder_info", "Testing Vulkan encoder before export…"))
                        probe_result = detect_vulkan_video_encoders()
                        self.events.put(("vulkan_detection_done", probe_result))
                        vulkan_info = probe_result.get("encoders", {}).get(selected_encoder_name)
                    if not vulkan_info:
                        details = "\n\n".join(probe_result.get("details", [])) if 'probe_result' in locals() else ""
                        raise RuntimeError(
                            "FFmpeg AV1 Vulkan encoding did not pass the same raw-frame upload test as the "
                            "working command. The app requires av1_vulkan, explicit Vulkan device initialization, "
                            "format=nv12,hwupload, and a successful encode. CPU encoding is still available.\n\n"
                            + (details or "No successful av1_vulkan test was returned.")
                        )
                    encoder_env.update(vulkan_info.get("env_overrides", {}))

                timing = settings["timing"]
                use_concat = not bool(timing["is_cfr"])
                frame_paths: list[str] = []
                frame_manifest_path: str | None = None
                if use_concat:
                    frame_temp_dir = tempfile.mkdtemp(
                        prefix=".stabilizer_frames_", dir=output_directory
                    )
                    frame_manifest_path = os.path.join(frame_temp_dir, "frames.ffconcat")
                    self.events.put((
                        "encoder_info",
                        "Variable-frame-rate source detected: preserving per-frame timestamps "
                        "through a temporary PNG sequence before FFmpeg encoding."
                    ))

                ffmpeg_command = build_ffmpeg_video_command(
                    settings,
                    temp_video_path,
                    vulkan_info,
                    frame_manifest_path=frame_manifest_path,
                )
                if settings["encoding_backend"] == "Vulkan Video (GPU)":
                    encoder_name = VULKAN_ENCODER_BY_CODEC[settings["codec_name"]]
                    vulkan_qp = settings["quality_value"]
                    vulkan_speed_level = VULKAN_AV1_SPEED_LEVELS[settings["speed_preset"]]
                    info_text = (
                        f"Vulkan Video GPU · {encoder_name} · "
                        f"{vulkan_info['device_name']} (device {vulkan_info['device_index']}) · "
                        f"NV12 + hwupload · QP {vulkan_qp} · "
                        f"speed level {vulkan_speed_level} · "
                        f"{vulkan_info.get('environment_mode', 'current environment')}"
                    )
                else:
                    encoder_name = CPU_ENCODER_BY_CODEC[settings["codec_name"]]
                    quality_spec = quality_control_spec("CPU (software)", settings["codec_name"])
                    if quality_spec["kind"] == "lossless":
                        quality_text = "lossless"
                    elif quality_spec["kind"] == "crf":
                        quality_text = f"CRF {settings['quality_value']}"
                    else:
                        quality_text = f"qscale {settings['quality_value']}"
                    info_text = (
                        f"CPU software · {encoder_name} · "
                        f"{quality_text} · speed={settings['speed_preset']}"
                    )

                scale = total_zoom_factor(settings["crop"], settings["zoom"])
                matrices = make_transform_matrices(
                    settings["corrections"],
                    settings["width"],
                    settings["height"],
                    scale,
                )
                matrices[:, 0, 2] += settings["shift_x"]
                matrices[:, 1, 2] += settings["shift_y"]

                # CFR clips use an exact rational rawvideo input rate. VFR clips
                # are written as lossless PNG frames and passed to FFmpeg through
                # an ffconcat manifest carrying each original PTS delta.
                if not use_concat:
                    encoder_log = tempfile.TemporaryFile(mode="w+b")
                    encoder_process = subprocess.Popen(
                        ffmpeg_command,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=encoder_log,
                        env=encoder_env,
                    )
                    if encoder_process.stdin is None:
                        raise RuntimeError("Could not open FFmpeg's raw stabilized-frame input pipe.")

                capture = cv2.VideoCapture(settings["input_path"])
                if not capture.isOpened():
                    raise RuntimeError("OpenCV could not reopen the source video for export.")

                frame_index = 0
                try:
                    while frame_index < len(matrices):
                        ok, frame = capture.read()
                        if not ok or frame is None:
                            break
                        if frame.shape[1] != settings["width"] or frame.shape[0] != settings["height"]:
                            raise RuntimeError(
                                "The source video dimensions changed during decoding; export was stopped."
                            )
                        stabilized = cv2.warpAffine(
                            frame,
                            matrices[frame_index],
                            (settings["width"], settings["height"]),
                            flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=(0, 0, 0),
                        )
                        if use_concat:
                            assert frame_temp_dir is not None
                            frame_path = os.path.join(frame_temp_dir, f"frame_{frame_index:08d}.png")
                            if not cv2.imwrite(
                                frame_path,
                                stabilized,
                                [cv2.IMWRITE_PNG_COMPRESSION, 1],
                            ):
                                raise RuntimeError(f"Could not write timestamped intermediate frame: {frame_path}")
                            frame_paths.append(frame_path)
                        else:
                            assert encoder_process is not None and encoder_process.stdin is not None
                            try:
                                encoder_process.stdin.write(stabilized.tobytes())
                            except (BrokenPipeError, OSError) as pipe_error:
                                if encoder_log is not None:
                                    encoder_log.flush()
                                    encoder_log.seek(0)
                                    log_text = encoder_log.read().decode("utf-8", errors="replace").strip()
                                else:
                                    log_text = ""
                                raise RuntimeError(
                                    "FFmpeg stopped while encoding corrected frames. "
                                    + (log_text or "No additional FFmpeg error text was reported.")
                                ) from pipe_error

                        frame_index += 1
                        if frame_index % 3 == 0 or frame_index == len(matrices):
                            activity = "Stabilizing frames" if use_concat else "Stabilizing and encoding"
                            self.events.put(("progress", (frame_index, len(matrices), activity)))
                finally:
                    capture.release()
                    capture = None

                if frame_index == 0:
                    raise RuntimeError("No frames were written. The source may have become unreadable.")
                if frame_index != len(matrices):
                    raise RuntimeError(
                        f"The source ended after {frame_index} frames, but motion analysis found {len(matrices)} frames. "
                        "The input file may have changed between analysis and export."
                    )
                if frame_index != int(timing["frame_count"]):
                    raise RuntimeError(
                        f"FFprobe found {timing['frame_count']} source frames but OpenCV exported {frame_index}. "
                        "The frame mapping is not safe, so export was stopped rather than silently changing timing."
                    )

                if use_concat:
                    assert frame_manifest_path is not None
                    write_ffconcat_manifest(
                        frame_paths,
                        list(timing["frame_durations"]),
                        frame_manifest_path,
                    )
                    encoder_log = tempfile.TemporaryFile(mode="w+b")
                    encoder_process = subprocess.Popen(
                        ffmpeg_command,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=encoder_log,
                        env=encoder_env,
                    )
                else:
                    assert encoder_process is not None
                    if encoder_process.stdin is not None:
                        encoder_process.stdin.close()

                assert encoder_process is not None
                return_code = encoder_process.wait()
                if return_code != 0:
                    if encoder_log is not None:
                        encoder_log.flush()
                        encoder_log.seek(0)
                        log_text = encoder_log.read().decode("utf-8", errors="replace").strip()
                    else:
                        log_text = ""
                    raise RuntimeError(
                        "FFmpeg video encoding failed: "
                        + (log_text or f"process exited with code {return_code}.")
                    )
                encoder_process = None
                if encoder_log is not None:
                    encoder_log.close()
                    encoder_log = None

                # Probe the actual intermediate, and use its presentation end
                # for audio muxing rather than frame_count / approximate FPS.
                encoded_timing = _probe_encoded_video_timing(temp_video_path)
                if int(encoded_timing["frame_count"]) != frame_index:
                    raise RuntimeError(
                        f"FFmpeg encoded {encoded_timing['frame_count']} frames, but OpenCV supplied {frame_index}."
                    )
                output_video_duration = float(encoded_timing["duration"])
                if not math.isfinite(output_video_duration) or output_video_duration <= 0:
                    raise RuntimeError("Could not determine the encoded video's presentation duration.")
                output_timing_label = (
                    f"CFR {encoded_timing['fps_rational']} fps"
                    if encoded_timing["is_cfr"] else "VFR · original frame timestamps"
                )
                self.events.put((
                    "encoder_info",
                    "ENCODER USED: " + info_text +
                    f" · {output_timing_label} · "
                    f"{encoded_timing['frame_count']} frames · {output_video_duration:.6f} s"
                ))


                if settings["keep_audio"]:
                    ffmpeg_path = find_external_tool("ffmpeg")
                    if ffmpeg_path is None:
                        raise RuntimeError("FFmpeg disappeared from PATH before audio muxing.")
                    command = [
                        ffmpeg_path,
                        "-hide_banner",
                        "-loglevel", "error",
                        "-y",
                        "-i", temp_video_path,
                        "-i", settings["input_path"],
                        "-map", "0:v:0",
                        "-map", "1:a?",
                        "-map_metadata", "1",
                        "-c:v", "copy",
                    ]
                    if settings["reencode_audio"]:
                        audio_codec, audio_bitrate = AUDIO_CODECS[
                            settings["container"]
                        ][settings["audio_codec_name"]]
                        command.extend(["-c:a", audio_codec, "-b:a", audio_bitrate])
                        if audio_codec == "libmp3lame":
                            # LAME supports mono/stereo and standard MP3 sample
                            # rates. Normalize unusual multichannel/high-rate
                            # sources so MP3 re-encoding works consistently.
                            command.extend(["-ac", "2", "-ar", "48000"])
                    else:
                        command.extend(["-c:a", "copy"])
                    # Trim mux output to the measured encoded video presentation
                    # duration, never to frame_count / OpenCV's estimated FPS.
                    command.extend(["-t", f"{output_video_duration:.12f}"])
                    if settings["container"] in ("MP4", "MOV"):
                        command.extend(["-video_track_timescale", "90000", "-movflags", "+faststart"])
                    descriptor, mux_temp_path = tempfile.mkstemp(
                        prefix=".stabilizer_mux_",
                        suffix=Path(output_path_string).suffix,
                        dir=output_directory,
                    )
                    os.close(descriptor)
                    os.unlink(mux_temp_path)
                    command.append(mux_temp_path)
                    completed = subprocess.run(
                        command,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if completed.returncode != 0:
                        error_text = completed.stderr.strip() or "FFmpeg returned an unknown error."
                        selected_audio_note = (
                            f"Selected audio encoder: {audio_codec}"
                            if settings["reencode_audio"] else "Audio mode: stream copy"
                        )
                        raise RuntimeError(
                            "FFmpeg could not mux/re-encode the original audio. "
                            "The intermediate stabilized video was kept at:\n"
                            f"{temp_video_path}\n\n{selected_audio_note}\n\n"
                            f"FFmpeg message:\n{error_text}"
                        )
                    os.replace(mux_temp_path, settings["output_path"])
                    mux_temp_path = None
                    try:
                        os.remove(temp_video_path)
                    except OSError:
                        pass
                    temp_video_path = None
                else:
                    os.replace(temp_video_path, settings["output_path"])
                    temp_video_path = None

                # Validate the delivery file after audio muxing (or direct move).
                final_timing = _probe_encoded_video_timing(settings["output_path"])
                if int(final_timing["frame_count"]) != frame_index:
                    raise RuntimeError(
                        f"Final output validation found {final_timing['frame_count']} video frames; "
                        f"{frame_index} were expected. The output file may be incomplete."
                    )
                if len(final_timing["timestamps"]) == len(timing["timestamps"]):
                    max_pts_error = max(
                        abs(a - b)
                        for a, b in zip(timing["timestamps"], final_timing["timestamps"])
                    )
                    source_time_base = _fraction_or_none(timing.get("source_time_base")) or Fraction(1, 90000)
                    output_time_base = _fraction_or_none(final_timing.get("source_time_base")) or Fraction(1, 90000)
                    pts_tolerance = max(
                        2.0 / 90000.0,
                        float(source_time_base + output_time_base) / 2.0 + 1e-9,
                    )
                    if max_pts_error > pts_tolerance:
                        self.events.put((
                            "encoder_info",
                            f"TIMING WARNING: final output differs from source PTS by up to "
                            f"{max_pts_error * 1000:.3f} ms."
                        ))
                self.events.put(("export_done", (settings["output_path"], frame_index)))
            except Exception as exc:
                detail = str(exc)
                if temp_video_path and os.path.exists(temp_video_path):
                    detail += f"\n\nIntermediate video retained at:\n{temp_video_path}"
                self.events.put(("error", ("Export failed", detail, traceback.format_exc())))
            finally:
                if capture is not None:
                    capture.release()
                if encoder_process is not None:
                    try:
                        if encoder_process.stdin is not None and not encoder_process.stdin.closed:
                            encoder_process.stdin.close()
                    except OSError:
                        pass
                    if encoder_process.poll() is None:
                        encoder_process.terminate()
                        try:
                            encoder_process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            encoder_process.kill()
                            encoder_process.wait()
                if encoder_log is not None:
                    encoder_log.close()
                if mux_temp_path and os.path.exists(mux_temp_path):
                    try:
                        os.remove(mux_temp_path)
                    except OSError:
                        pass
                if frame_temp_dir and os.path.isdir(frame_temp_dir):
                    shutil.rmtree(frame_temp_dir, ignore_errors=True)

        threading.Thread(target=worker, daemon=True).start()

    def _poll_events(self) -> None:
        try:
            while True:
                event_name, payload = self.events.get_nowait()
                if event_name == "progress":
                    current, total, activity = payload
                    if total > 0:
                        self.progress.configure(maximum=total, value=current)
                        percent = 100.0 * current / total
                        self.status.set(f"{activity}: {current:,} / {total:,} frames ({percent:.1f}%).")
                    else:
                        self.status.set(f"{activity}: {current:,} frames processed…")
                elif event_name == "analysis_done":
                    result, bounds = payload
                    self.analysis = result
                    self._set_motion_preview(result)
                    settings_still_match = (
                        result["algorithm"] == self.algorithm.get()
                        and result["smoothing_radius"] == int(self.smoothing_radius.get())
                        and result.get("stabilization_mode", "Smooth stabilization") == self.stabilization_mode.get()
                    )
                    if settings_still_match:
                        self._apply_shift_bounds(bounds)
                    else:
                        self.limits_dirty = False
                        self.shift_bounds = None
                        self.black_bar_geometry = None
                        self.shift_limit_text.set("Tracking settings changed during analysis. Re-run motion analysis.")
                    self._set_busy(False)
                    self.export_button.configure(state="normal" if settings_still_match else "disabled")
                    self.limits_button.configure(state="normal")
                    duration = result["frame_count"] / result["fps"]
                    if not settings_still_match:
                        self.status.set("Tracking settings changed during analysis. Update them and run motion analysis again.")
                    else:
                        self._update_shift_warning()
                        self.status.set(
                            f"Analysis complete: {result['frame_count']:,} frames, {duration:.1f} seconds. "
                            f"Tracking estimates interpolated for {result['failed_estimates']:,} frame transitions."
                        )
                elif event_name == "encoder_info":
                    self.encoder_info.set(str(payload))
                elif event_name == "vulkan_detection_done":
                    self.vulkan_test_running = False
                    self.vulkan_capabilities = dict(payload.get("encoders", {}))
                    self.vulkan_status.set(str(payload.get("status", "Vulkan test finished.")))
                    self._refresh_codec_choices()
                    if hasattr(self, "vulkan_test_button"):
                        self.vulkan_test_button.configure(state="normal")
                    if payload.get("details"):
                        detail_summary = " | ".join(str(item).replace("\n", " ") for item in payload["details"][:2])
                        self.vulkan_status.set(self.vulkan_status.get() + " Details: " + detail_summary[:600])
                elif event_name == "export_done":
                    output_path, frame_count = payload
                    self._set_busy(False)
                    self.progress.configure(value=self.progress["maximum"])
                    self.status.set(f"Export complete: {frame_count:,} frames written to {output_path}")
                    messagebox.showinfo("Export complete", f"Stabilized video saved to:\n{output_path}")
                    self.export_button.configure(state="normal")
                elif event_name == "error":
                    title, detail, _trace = payload
                    self._set_busy(False)
                    self.status.set(title + ". See the error dialog for details.")
                    messagebox.showerror(title, detail)
                    if self.analysis is not None and self._analysis_matches_controls():
                        self.export_button.configure(state="normal")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)


def main() -> None:
    root = tk.Tk()
    app = VideoStabilizerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
