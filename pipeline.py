"""
Core pipeline: orchestrates the flythrough video generation workflow.

Flow:
  1. User sets a metaprompt (style guide / format template)
  2. User defines scenes (manually or via auto-plan)
  3. For each scene:
     a. User writes/edits the scene description
     b. LLM rewrites it using the metaprompt style + motion continuity
     c. User reviews the generated Veo prompt, can tweak it
     d. Veo generates N candidates
     e. User selects one (or regenerates)
     f. Last frame extracted, motion_context carried forward
     g. Optional: extend the approved clip 1-2x
  4. All approved clips concatenated → final video
"""

import time
import logging
from pathlib import Path
from dataclasses import dataclass, field

from veo_client import VeoClient
from llm_client import LLMClient, Scene, ScenePlan
from video_utils import (
    extract_last_frame, extract_first_frame, concatenate_videos, generate_thumbnail,
    trim_trailing_second, trim_to_optimal_point,
)

logger = logging.getLogger(__name__)


@dataclass
class ApprovedClip:
    """A clip that has been approved by the user and added to the chain."""
    scene_idx: int
    video_path: Path           # Trimmed clip (used for preview)
    last_frame_path: Path
    veo_prompt: str            # The final prompt sent to Veo
    motion_context: str        # Motion state at end (carried forward)
    original_path: Path = None  # Untrimmed candidate (used for final concat trimming)


@dataclass
class PipelineState:
    """Full state of the generation pipeline."""
    # Configuration
    output_dir: Path = Path("outputs")
    metaprompt: str = ""

    # Scenes (editable list)
    scenes: list[Scene] = field(default_factory=list)
    current_scene_idx: int = 0

    # Approved chain
    approved_clips: list[ApprovedClip] = field(default_factory=list)
    previous_motion_context: str | None = None  # Carried forward

    # Current scene's prompt (LLM-generated, user-editable)
    current_veo_prompt: str = ""

    # Current generation round
    candidates: list[Path] = field(default_factory=list)
    candidate_thumbnails: list[Path] = field(default_factory=list)

    # Extend tracking per scene
    extend_count: dict[int, int] = field(default_factory=dict)

    @property
    def total_scenes(self) -> int:
        return len(self.scenes)

    @property
    def is_complete(self) -> bool:
        return len(self.scenes) > 0 and self.current_scene_idx >= self.total_scenes

    @property
    def current_scene(self) -> Scene | None:
        if self.current_scene_idx < self.total_scenes:
            return self.scenes[self.current_scene_idx]
        return None

    @property
    def final_video_path(self) -> Path:
        return self.output_dir / "final_flythrough.mp4"


class Pipeline:
    """Orchestrates the full flythrough video generation workflow."""

    def __init__(
        self,
        veo: VeoClient,
        llm: LLMClient,
        output_dir: str | Path = "outputs",
        candidate_count: int = 2,
        aspect_ratio: str = "16:9",
        default_duration: int = 8,
        resolution: str = "720p",
    ):
        self.veo = veo
        self.llm = llm
        self.state = PipelineState(output_dir=Path(output_dir))
        self.candidate_count = candidate_count
        self.aspect_ratio = aspect_ratio
        self.default_duration = default_duration
        self.resolution = resolution

    # ── scene management ────────────────────────────────────────────

    def add_scene(self, description: str, duration: int | None = None) -> Scene:
        """Add a new scene to the plan."""
        idx = len(self.state.scenes)
        scene = Scene(
            scene_number=idx,
            description=description,
            prompt="",
            motion_context="",
            duration_seconds=duration or self.default_duration,
        )
        self.state.scenes.append(scene)
        return scene

    def remove_scene(self, idx: int):
        """Remove a scene by index."""
        if 0 <= idx < len(self.state.scenes):
            self.state.scenes.pop(idx)
            # Renumber
            for i, s in enumerate(self.state.scenes):
                s.scene_number = i

    def update_scene_description(self, idx: int, description: str):
        """Edit a scene's description."""
        if 0 <= idx < len(self.state.scenes):
            self.state.scenes[idx].description = description
            self.state.scenes[idx].prompt = ""       # Invalidate old prompt
            self.state.scenes[idx].motion_context = ""

    def auto_plan(self, concept: str, num_scenes: int = 5) -> list[Scene]:
        """Auto-generate a scene plan from a concept (optional convenience)."""
        plan = self.llm.auto_plan_scenes(concept, num_scenes=num_scenes,
                                         default_duration=self.default_duration,
                                         aspect_ratio=self.aspect_ratio)
        self.state.scenes = plan.scenes
        self.state.current_scene_idx = 0
        return self.state.scenes

    # ── prompt generation (LLM rewrite) ────────────────────────────

    def generate_prompt_for_current_scene(self) -> str:
        """Use the LLM to rewrite the current scene's description into a
        Veo-optimized prompt that follows the metaprompt style and carries
        forward motion continuity from the previous clip.

        Returns the generated Veo prompt.
        """
        scene = self.state.current_scene
        if scene is None:
            raise ValueError("No current scene")

        if not self.state.metaprompt:
            raise ValueError("Metaprompt (style guide) is required for prompt generation")

        veo_prompt, motion_context = self.llm.generate_veo_prompt(
            metaprompt=self.state.metaprompt,
            scene_description=scene.description,
            previous_motion_context=self.state.previous_motion_context,
            aspect_ratio=self.aspect_ratio,
            duration_seconds=scene.duration_seconds,
        )

        # Store results
        self.state.current_veo_prompt = veo_prompt
        scene.prompt = veo_prompt
        scene.motion_context = motion_context

        return veo_prompt

    # ── video generation ────────────────────────────────────────────

    def generate_candidates(
        self,
        prompt: str | None = None,
        duration: int | None = None,
    ) -> list[Path]:
        """Generate candidate videos for the current scene.

        Uses the stored veo_prompt. If there's a previous approved clip,
        its last frame is used as the first frame for image-to-video.

        Generates candidates sequentially (1 per API call) because the
        Veo API enforces sampleCount=1 for many API keys.
        """
        scene = self.state.current_scene
        if scene is None:
            raise ValueError("No current scene")

        prompt = prompt or self.state.current_veo_prompt or scene.prompt
        if not prompt:
            raise ValueError("No prompt available — generate one first")

        dur = duration or scene.duration_seconds
        cand_dir = self.state.output_dir / f"scene_{self.state.current_scene_idx:02d}"
        cand_dir.mkdir(parents=True, exist_ok=True)

        # Check if we have a previous last frame
        last_frame = None
        if self.state.approved_clips:
            last_frame = self.state.approved_clips[-1].last_frame_path

        # Generate candidates one at a time (Veo sampleCount limit)
        all_paths = []
        for i in range(self.candidate_count):
            logger.info("Scene %d: generating candidate %d/%d",
                        self.state.current_scene_idx, i + 1, self.candidate_count)

            # Use unique subdir so downloads don't overwrite each other
            round_dir = cand_dir / f"round_{i}"
            round_dir.mkdir(parents=True, exist_ok=True)

            if last_frame and last_frame.exists():
                operation = self.veo.generate_from_image(
                    prompt=prompt,
                    image_path=last_frame,
                    aspect_ratio=self.aspect_ratio,
                    duration_seconds=dur,
                    resolution=self.resolution,
                    number_of_videos=1,
                )
            else:
                operation = self.veo.generate_from_text(
                    prompt=prompt,
                    aspect_ratio=self.aspect_ratio,
                    duration_seconds=dur,
                    resolution=self.resolution,
                    number_of_videos=1,
                )

            # Poll and download to unique subdir
            paths = self._poll_and_download(operation, round_dir)
            if paths:
                # Move to main cand_dir as candidate_N.mp4
                target = cand_dir / f"candidate_{i}.mp4"
                paths[0].rename(target)
                all_paths.append(target)

        # Generate thumbnails
        self.state.candidates = all_paths
        self.state.candidate_thumbnails = []
        for i, p in enumerate(all_paths):
            thumb = cand_dir / f"thumb_{i}.jpg"
            generate_thumbnail(p, thumb, time_offset=1.0)
            self.state.candidate_thumbnails.append(thumb)

        return all_paths

    def extend_approved_clip(
        self,
        clip_idx: int | None = None,
        extend_prompt: str | None = None,
    ) -> list[Path]:
        """Extend an approved clip. Defaults to the most recently approved clip."""
        if clip_idx is None:
            clip_idx = len(self.state.approved_clips) - 1

        clip = self.state.approved_clips[clip_idx]
        scene_idx = clip.scene_idx

        # Track extend count (max 2)
        count = self.state.extend_count.get(scene_idx, 0)
        if count >= 2:
            raise ValueError(f"Scene {scene_idx} already extended {count} times (max 2)")

        prompt = extend_prompt or clip.veo_prompt
        video_bytes = clip.video_path.read_bytes()

        ext_dir = self.state.output_dir / f"scene_{scene_idx:02d}" / "extended"
        ext_dir.mkdir(parents=True, exist_ok=True)

        operation = self.veo.extend_video(
            prompt=prompt,
            video_bytes=video_bytes,
            aspect_ratio=self.aspect_ratio,
            number_of_videos=1,
        )
        paths = self._poll_and_download(operation, ext_dir)

        # Replace the clip with the extended version
        if paths:
            clip.video_path = paths[0]
            # Re-extract last frame
            extract_last_frame(paths[0], clip.last_frame_path)
            self.state.extend_count[scene_idx] = count + 1

        return paths

    # ── approve / advance ──────────────────────────────────────────

    def approve_candidate(self, candidate_idx: int) -> ApprovedClip:
        """Approve a candidate. Stores both the original (untrimmed) clip and a
        trimmed preview. The DEFINITIVE per-transition trimming is done at
        build_final_video() time, where the full ordered clip list is available.

        The last frame is extracted from a fixed 1s-trimmed version so the next
        clip's first-frame conditioning uses meaningful content (not Veo fade-out).
        """
        scene = self.state.current_scene
        if scene is None:
            raise ValueError("No current scene")

        original_path = self.state.candidates[candidate_idx]
        scene_dir = self.state.output_dir / f"scene_{self.state.current_scene_idx:02d}"

        # Trimmed preview (fixed 1s) — also used for last-frame extraction
        trimmed_path = scene_dir / "approved_trimmed.mp4"
        trim_trailing_second(original_path, trimmed_path)

        # Extract the TRUE last frame of the trimmed clip for next-clip conditioning
        last_frame_path = self.state.output_dir / f"last_frame_scene_{self.state.current_scene_idx:02d}.jpg"
        extract_last_frame(trimmed_path, last_frame_path)

        clip = ApprovedClip(
            scene_idx=self.state.current_scene_idx,
            video_path=trimmed_path,
            last_frame_path=last_frame_path,
            veo_prompt=self.state.current_veo_prompt,
            motion_context=scene.motion_context,
            original_path=original_path,
        )

        self.state.approved_clips.append(clip)
        self.state.previous_motion_context = scene.motion_context
        self.state.current_scene_idx += 1
        self.state.candidates = []
        self.state.candidate_thumbnails = []
        self.state.current_veo_prompt = ""

        logger.info("Approved clip for scene %d: %s", clip.scene_idx, original_path.name)
        return clip

    def skip_scene(self):
        """Skip current scene without generating."""
        self.state.current_scene_idx += 1
        self.state.current_veo_prompt = ""
        self.state.candidates = []
        self.state.candidate_thumbnails = []

    # ── final video ─────────────────────────────────────────────────

    def build_final_video(self) -> Path:
        """Concatenate all approved clips into the final flythrough video.

        For each transition (clip N → N+1), finds the frame in clip N that best
        matches clip N+1's TRUE first frame, and trims clip N at exactly that
        point. This removes Veo's trailing fade-out and makes the cut land on the
        frame the next clip actually continues from. The last clip is kept full.
        """
        if not self.state.approved_clips:
            raise ValueError("No approved clips to concatenate")

        clips = self.state.approved_clips
        trimmed_paths = []

        for i, clip in enumerate(clips):
            src = clip.original_path or clip.video_path
            scene_dir = self.state.output_dir / f"scene_{clip.scene_idx:02d}"
            out = scene_dir / "final_segment.mp4"

            if i < len(clips) - 1:
                # Extract the TRUE first frame of the next clip
                next_src = clips[i + 1].original_path or clips[i + 1].video_path
                next_first = scene_dir / "_next_first_frame.jpg"
                extract_first_frame(next_src, next_first)

                # Trim clip N at the frame that best matches next clip's first frame
                trim_to_optimal_point(src, out, next_first)
                logger.info("Scene %d: trimmed to optimal match with next clip", clip.scene_idx)
            else:
                # Last clip — keep full length (just copy)
                import shutil
                shutil.copy(src, out)
                logger.info("Scene %d: last clip, kept full length", clip.scene_idx)

            trimmed_paths.append(out)

        output = self.state.final_video_path
        concatenate_videos(trimmed_paths, output)
        logger.info("Built final video: %s (%d clips)", output, len(trimmed_paths))
        return output

    # ── helpers ────────────────────────────────────────────────────

    def _poll_and_download(self, operation, output_dir: Path) -> list[Path]:
        """Poll until done, download all videos, generate thumbnails."""
        while not operation.done:
            time.sleep(10)
            operation = self.veo.poll_operation(operation)
            logger.debug("Polling operation %s... done=%s", operation.name, operation.done)

        if operation.error:
            raise RuntimeError(f"Video generation failed: {operation.error}")

        paths = self.veo.download_videos(operation, output_dir)

        # Generate thumbnails
        self.state.candidates = paths
        self.state.candidate_thumbnails = []
        for i, p in enumerate(paths):
            thumb = output_dir / f"thumb_{i}.jpg"
            generate_thumbnail(p, thumb, time_offset=1.0)
            self.state.candidate_thumbnails.append(thumb)

        return paths
