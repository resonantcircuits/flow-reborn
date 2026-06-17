"""
Google Veo 3.1 video generation client via Gemini API.

Handles: text-to-video, image-to-video (first-frame conditioning),
video extension, operation polling, download, and last-frame extraction.
"""

import time
import logging
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

# Model identifiers
VEO_MODEL = "veo-3.1-generate-preview"

# Resolution / duration mappings
RESOLUTIONS = {
    "720p": [4, 6, 8],
    "1080p": [8],
}


class VeoClient:
    """Wraps the Google GenAI SDK for Veo video generation."""

    def __init__(self, api_key: str, model: str = VEO_MODEL):
        self.client = genai.Client(api_key=api_key)
        self.model = model

    # ── text-to-video ──────────────────────────────────────────────

    def generate_from_text(
        self,
        prompt: str,
        aspect_ratio: str = "16:9",
        duration_seconds: int = 8,
        resolution: str = "720p",
        number_of_videos: int = 1,
        negative_prompt: str = "",
    ) -> types.Operation:
        """Start a text-to-video generation. Returns an Operation to poll."""
        config = types.GenerateVideosConfig(
            aspect_ratio=aspect_ratio,
            duration_seconds=duration_seconds,
            resolution=resolution,
            number_of_videos=number_of_videos,
        )
        if negative_prompt:
            config.negative_prompt = negative_prompt

        operation = self.client.models.generate_videos(
            model=self.model,
            prompt=prompt,
            config=config,
        )
        logger.info(
            "Started text-to-video: model=%s duration=%ds n=%d",
            self.model,
            duration_seconds,
            number_of_videos,
        )
        return operation

    # ── image-to-video (first-frame conditioning) ──────────────────

    def generate_from_image(
        self,
        prompt: str,
        image_path: str | Path,
        aspect_ratio: str = "16:9",
        duration_seconds: int = 8,
        resolution: str = "720p",
        number_of_videos: int = 1,
        negative_prompt: str = "",
    ) -> types.Operation:
        """Start an image-to-video generation using the image as first frame."""
        image_path = Path(image_path)

        # Determine mime type from extension
        ext = image_path.suffix.lower()
        mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                     ".png": "image/png", ".webp": "image/webp"}
        mime_type = mime_map.get(ext, "image/jpeg")

        # Create proper Image object with bytes and mime type
        image_bytes = image_path.read_bytes()
        image = types.Image(image_bytes=image_bytes, mime_type=mime_type)
        logger.info("Loaded image for first-frame: %s (%d bytes, %s)",
                     image_path, len(image_bytes), mime_type)

        config = types.GenerateVideosConfig(
            aspect_ratio=aspect_ratio,
            duration_seconds=duration_seconds,
            resolution=resolution,
            number_of_videos=number_of_videos,
        )
        if negative_prompt:
            config.negative_prompt = negative_prompt

        operation = self.client.models.generate_videos(
            model=self.model,
            prompt=prompt,
            image=image,
            config=config,
        )
        logger.info(
            "Started image-to-video: model=%s image=%s duration=%ds n=%d",
            self.model,
            image_path,
            duration_seconds,
            number_of_videos,
        )
        return operation

    # ── video extension ────────────────────────────────────────────

    def extend_video(
        self,
        prompt: str,
        video_bytes: bytes,
        aspect_ratio: str = "16:9",
        number_of_videos: int = 1,
    ) -> types.Operation:
        """Extend a previously generated Veo video by ~7 seconds.

        The video_bytes must be from a Veo-generated video.
        Extension only works at 720p.
        """
        # Upload the video via File API
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(video_bytes)
            video_path = f.name

        try:
            video_file = self.client.files.upload(file=video_path)
            logger.info("Uploaded video for extension: %s", video_file.name)

            while True:
                vf = self.client.files.get(name=video_file.name)
                if vf.state == "ACTIVE":
                    break
                time.sleep(1)

            config = types.GenerateVideosConfig(
                aspect_ratio=aspect_ratio,
                number_of_videos=number_of_videos,
            )

            operation = self.client.models.generate_videos(
                model=self.model,
                prompt=prompt,
                video=video_file,
                config=config,
            )
            logger.info("Started video extension: n=%d", number_of_videos)
            return operation
        finally:
            Path(video_path).unlink(missing_ok=True)

    # ── polling ────────────────────────────────────────────────────

    def poll_operation(self, operation: types.Operation) -> types.Operation:
        """Refresh an operation's state. Non-blocking — call repeatedly."""
        return self.client.operations.get(operation)

    # ── download ───────────────────────────────────────────────────

    def download_videos(
        self, operation: types.Operation, output_dir: str | Path
    ) -> list[Path]:
        """Download all generated videos from a completed operation.

        Returns list of file paths.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        paths = []
        response = operation.response

        # Log the raw response structure for debugging
        logger.info("Operation response type: %s", type(response).__name__)
        if isinstance(response, dict):
            logger.info("Response keys: %s", list(response.keys()))
            generated = response.get("generated_videos", [])
        else:
            generated = getattr(response, "generated_videos", [])

        logger.info("generated_videos count: %d, type: %s", len(generated) if generated else 0,
                     type(generated).__name__ if generated else "None")

        for i, gv in enumerate(generated):
            file_path = output_dir / f"candidate_{i}.mp4"
            logger.info("Processing generated_video %d: type=%s", i, type(gv).__name__)

            try:
                # Get the video object
                if isinstance(gv, dict):
                    video_obj = gv.get("video")
                    logger.info("  video from dict: type=%s", type(video_obj).__name__ if video_obj else "None")
                else:
                    video_obj = getattr(gv, "video", None)
                    logger.info("  video from attr: type=%s", type(video_obj).__name__ if video_obj else "None")

                if video_obj is None:
                    logger.warning("  No video object found for candidate %d", i)
                    continue

                # Try saving: .save() but may fail for remote URIs
                saved = False
                if hasattr(video_obj, "save"):
                    try:
                        video_obj.save(str(file_path))
                        logger.info("  Saved via .save(): %s", file_path)
                        saved = True
                    except NotImplementedError:
                        logger.info("  .save() not supported (remote video), downloading via SDK...")
                    except Exception as e:
                        logger.warning("  .save() failed: %s", e)

                # Use SDK's authenticated download (handles GCS auth)
                if not saved:
                    try:
                        data = self.client.files.download(file=video_obj)
                        file_path.write_bytes(data)
                        logger.info("  Downloaded via files.download(): %d bytes", len(data))
                        saved = True
                    except Exception as e:
                        logger.warning("  files.download() failed: %s", e)

                # Fallback: raw URI (may need auth, likely 403)
                if not saved and hasattr(video_obj, "uri") and video_obj.uri:
                    try:
                        import urllib.request
                        data = urllib.request.urlopen(video_obj.uri).read()
                        file_path.write_bytes(data)
                        logger.info("  Downloaded via raw .uri: %d bytes", len(data))
                        saved = True
                    except Exception as e:
                        logger.warning("  Raw .uri failed: %s", e)

                if not saved and hasattr(video_obj, "data") and video_obj.data:
                    file_path.write_bytes(video_obj.data)
                    logger.info("  Wrote via .data: %d bytes", len(video_obj.data))
                    saved = True

                if not saved:
                    raw = bytes(video_obj) if hasattr(video_obj, "__bytes__") else None
                    if raw:
                        file_path.write_bytes(raw)
                        logger.info("  Converted to bytes: %d bytes", len(raw))
                        saved = True

                if file_path.exists() and file_path.stat().st_size > 0:
                    paths.append(file_path)
                    logger.info("  ✓ Downloaded candidate %d: %s (%d bytes)",
                                i, file_path.name, file_path.stat().st_size)
                else:
                    logger.warning("  Downloaded file is empty or missing: %s", file_path)

            except Exception as e:
                logger.warning("  Failed to download candidate %d: %s", i, e, exc_info=True)
                continue

        logger.info("Downloaded %d/%d videos to %s", len(paths), len(generated) if generated else 0, output_dir)
        return paths
