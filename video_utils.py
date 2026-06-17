"""
Video utilities — FFmpeg-based frame extraction, concatenation, and preview.
No heavy dependencies beyond ffmpeg on the system PATH.
"""

import subprocess
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def extract_last_frame(video_path: str | Path, output_path: str | Path) -> Path:
    """Extract the exact last frame of a video as a high-quality JPEG.

    IMPORTANT: This extracts the ACTUAL last frame. Any Veo fade-out trimming
    must be done BEFORE calling this function (via trim_trailing_second or
    trim_to_optimal_point). This function does NOT apply any offset.

    Args:
        video_path: Path to input video (should already be trimmed if needed)
        output_path: Path for output JPEG

    Returns:
        Path to the extracted frame image
    """
    video_path = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Extract the LAST frame using sseof
    cmd = [
        "ffmpeg", "-y",
        "-sseof", "-1",
        "-i", str(video_path),
        "-update", "1",
        "-q:v", "1",
        "-frames:v", "1",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0 or not output_path.exists() or output_path.stat().st_size == 0:
        # Fallback: get duration, seek to last 0.1s
        return _extract_last_frame_fallback(video_path, output_path)

    logger.info("Extracted last frame: %s → %s (%d bytes)",
                video_path.name, output_path.name, output_path.stat().st_size)
    return output_path


def trim_trailing_second(video_path: str | Path, output_path: str | Path) -> Path:
    """Trim approximately the last second from a video clip.

    Veo 3.1 adds ~1s of fade-out/filler at the end. Trimming it ensures
    seamless concatenation with the next clip.
    """
    video_path = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Get duration
    probe_cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(probe_cmd, capture_output=True, text=True)
    try:
        duration = float(result.stdout.strip())
    except (ValueError, AttributeError):
        return video_path  # Can't determine, leave as-is

    new_duration = max(1.0, duration - 1.0)

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-t", str(new_duration),
        "-c", "copy",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.warning("Stream-copy trim failed, re-encoding: %s", result.stderr[-200:])
        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-t", str(new_duration),
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k",
            str(output_path),
        ]
        subprocess.run(cmd, capture_output=True, text=True)

    logger.info("Trimmed %s from %.2fs to %.2fs", video_path.name, duration, new_duration)
    return output_path


def find_optimal_trim_point(
    clip_n: Path,
    clip_n1_first_frame: Path,
    search_window: float = 2.0,
    fps: int = 24,
) -> float | None:
    """Find the exact timestamp in clip N where the visual content best matches
    the first frame of clip N+1.

    Veo adds ~1s of fade-out at the end of each clip. This searches the last
    `search_window` seconds of clip N at full frame rate (24fps) for the frame
    most similar to clip N+1's first frame, and returns the timestamp +1 frame
    (so the matching frame is INCLUDED in the trimmed clip).

    Returns:
        Timestamp (seconds) to trim clip N to, or None on failure.
    """
    from PIL import Image
    import numpy as np

    # Get clip N duration
    probe_cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(clip_n),
    ]
    result = subprocess.run(probe_cmd, capture_output=True, text=True)
    try:
        duration = float(result.stdout.strip())
    except (ValueError, AttributeError):
        return None

    # Extract frames from the search window at the end of clip N
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        start_time = max(0, duration - search_window)
        extract_frames_at_fps(clip_n, start_time, search_window, fps, tmp)

        frames = sorted(tmp.glob("frame_*.png"))
        if not frames:
            return duration - 1.0  # Fallback

        # Load the target (first frame of N+1)
        target = np.array(Image.open(clip_n1_first_frame).convert("RGB").resize((320, 180)),
                          dtype=np.float64)

        # Compare each frame
        best_score = -1.0
        best_idx = 0
        scores = []

        for i, fpath in enumerate(frames):
            try:
                img = np.array(Image.open(fpath).convert("RGB"), dtype=np.float64)
                mae = np.mean(np.abs(img - target)) / 255.0
                score = 1.0 - mae
                scores.append(score)
                if score > best_score:
                    best_score = score
                    best_idx = i
            except Exception:
                scores.append(0.0)

        if best_score < 0.85:
            # Match too poor — fall back to fixed 1-second trim
            logger.warning(
                "Best frame match only %.4f (< 0.85 threshold), using fixed 1s trim", best_score
            )
            return max(1.0, duration - 1.0)

        # Convert frame index to timestamp.
        # Trim to include the matched frame: cut just AFTER it (+1 frame).
        time_per_frame = 1.0 / fps
        best_time = start_time + (best_idx * time_per_frame)
        new_duration = best_time + time_per_frame  # include the matched frame

        logger.info(
            "Optimal trim: best match at %.3fs (frame %d/%d, score=%.4f), "
            "trimming from %.2fs to %.3fs (removed %.3fs)",
            best_time, best_idx, len(frames), best_score,
            duration, new_duration, duration - new_duration
        )
        return new_duration


def trim_to_optimal_point(
    video_path: str | Path,
    output_path: str | Path,
    next_clip_first_frame: str | Path,
) -> Path:
    """Trim a video to its optimal end point where it best matches the next clip's
    first frame. Falls back to fixed 1-second trim if dynamic matching fails.
    """
    video_path = Path(video_path)
    output_path = Path(output_path)
    next_clip_first_frame = Path(next_clip_first_frame)

    optimal_duration = find_optimal_trim_point(video_path, next_clip_first_frame)
    if optimal_duration is None:
        optimal_duration = max(1.0, _get_duration(video_path) - 1.0)

    return _trim_to_duration(video_path, output_path, optimal_duration)


def _get_duration(video_path: Path) -> float:
    probe_cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(probe_cmd, capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except (ValueError, AttributeError):
        return 8.0


def extract_first_frame(video_path: str | Path, output_path: str | Path) -> Path:
    """Extract the exact FIRST frame of a video as a high-quality JPEG."""
    video_path = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-frames:v", "1",
        "-q:v", "1",
        str(output_path),
    ]
    subprocess.run(cmd, capture_output=True, text=True)
    return output_path


def _trim_to_duration(video_path: Path, output_path: Path, new_duration: float) -> Path:
    """Trim a video to a specific duration with FRAME-ACCURATE cutting.

    Re-encodes (does NOT use -c copy) so the cut lands exactly at new_duration
    rather than snapping to the nearest keyframe.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-t", str(new_duration),
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k",
        "-avoid_negative_ts", "make_zero",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.warning("Frame-accurate trim failed: %s", result.stderr[-300:])
        raise RuntimeError(f"Trim failed for {video_path}")

    logger.info("Trimmed %s to %.3fs (frame-accurate)", video_path.name, new_duration)
    return output_path


def extract_frames_at_fps(
    video_path: Path, start_time: float, duration: float, fps: int, output_dir: Path
) -> list[Path]:
    """Extract frames at given FPS from a time range. Returns sorted frame paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "ffmpeg", "-y",
        "-ss", str(start_time),
        "-t", str(duration),
        "-i", str(video_path),
        "-vf", f"fps={fps},scale=320:180",
        f"{output_dir}/frame_%04d.png",
    ], capture_output=True, text=True, timeout=30)
    return sorted(output_dir.glob("frame_*.png"))


def _extract_last_frame_fallback(video_path: Path, output_path: Path) -> Path:
    """Fallback: get video duration, then seek to the last second."""
    # Get duration
    probe_cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(probe_cmd, capture_output=True, text=True)
    try:
        duration = float(result.stdout.strip())
    except (ValueError, AttributeError):
        duration = 8.0  # Assume 8-second Veo clip

    seek_time = max(0, duration - 0.5)

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(seek_time),
        "-i", str(video_path),
        "-update", "1",
        "-q:v", "1",
        "-frames:v", "1",
        str(output_path),
    ]
    subprocess.run(cmd, capture_output=True, text=True)

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to extract last frame from {video_path}")

    return output_path


def concatenate_videos(
    video_paths: list[str | Path],
    output_path: str | Path,
    re_encode: bool = True,
) -> Path:
    """Concatenate multiple video clips into one continuous video.

    Args:
        video_paths: Ordered list of video files to join
        output_path: Output file path
        re_encode: If True, re-encodes all clips for seamless join.
                   If False, uses stream copy (faster but may have timing issues).

    Returns:
        Path to the concatenated output video
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if len(video_paths) == 1:
        # Single clip — just copy
        import shutil
        shutil.copy(video_paths[0], output_path)
        return output_path

    if re_encode:
        return _concat_reencode(video_paths, output_path)
    else:
        return _concat_stream_copy(video_paths, output_path)


def _concat_stream_copy(video_paths: list[str | Path], output_path: Path) -> Path:
    """Fast concatenation using stream copy (no re-encoding)."""
    # Write file list for ffmpeg concat demuxer
    list_path = output_path.with_suffix(".txt")
    with open(list_path, "w") as f:
        for vp in video_paths:
            f.write(f"file '{Path(vp).absolute()}'\n")

    cmd = [
        "ffmpeg", "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", str(list_path),
        "-c", "copy",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    list_path.unlink(missing_ok=True)

    if result.returncode != 0:
        logger.warning("Stream copy failed, falling back to re-encode: %s", result.stderr[-200:])
        return _concat_reencode(video_paths, output_path)

    return output_path


def _concat_reencode(video_paths: list[str | Path], output_path: Path) -> Path:
    """Reliable concatenation with re-encoding for seamless joins."""
    # Build filter complex: concat all inputs
    inputs = []
    for vp in video_paths:
        inputs.extend(["-i", str(vp)])

    # Build concat filter
    filter_parts = []
    for i in range(len(video_paths)):
        filter_parts.append(f"[{i}:v:0][{i}:a:0?]")

    filter_str = f"{' '.join(filter_parts)} concat=n={len(video_paths)}:v=1:a=1 [v][a]"

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", filter_str,
        "-map", "[v]",
        "-map", "[a]",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-c:a", "aac",
        "-b:a", "192k",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"Video concatenation failed: {result.stderr[-500:]}")

    logger.info("Concatenated %d videos → %s", len(video_paths), output_path)
    return output_path


def generate_thumbnail(
    video_path: str | Path,
    output_path: str | Path,
    time_offset: float = 1.0,
) -> Path:
    """Extract a thumbnail frame from a video at the given time offset."""
    video_path = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(time_offset),
        "-i", str(video_path),
        "-vframes", "1",
        "-q:v", "2",
        str(output_path),
    ]
    subprocess.run(cmd, capture_output=True, text=True)
    return output_path


def check_ffmpeg() -> bool:
    """Verify ffmpeg and ffprobe are available on the system."""
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, timeout=5)
        subprocess.run(["ffprobe", "-version"], capture_output=True, timeout=5)
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
