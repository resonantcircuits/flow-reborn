"""
LLM client for OpenRouter — prompt rewriting, metaprompt style enforcement,
and motion continuity management.

The metaprompt defines a **style template** (format, vocabulary, information to include).
For each scene, the user writes a scene description and the LLM rewrites it to:
  1. Follow the metaprompt's format and style conventions
  2. Incorporate motion continuity from the previous clip

Also supports auto-planning: LLM can decompose a conceptual description into
a scene plan that the user can then edit.
"""

import json
import logging
from dataclasses import dataclass, field

from openai import OpenAI

logger = logging.getLogger(__name__)

# Models that work well for creative prompt writing
DEFAULT_MODEL = "anthropic/claude-sonnet-4"


@dataclass
class Scene:
    """A single scene in the flythrough journey."""
    scene_number: int
    description: str          # User's description of what happens
    prompt: str               # Veo-optimized generation prompt (LLM-generated)
    motion_context: str       # Motion description to carry forward
    duration_seconds: int = 8


@dataclass
class ScenePlan:
    """Full decomposition of a metaprompt into scenes (for auto-plan mode)."""
    scenes: list[Scene] = field(default_factory=list)
    overall_style: str = ""   # Global visual style notes


class LLMClient:
    """Wraps OpenRouter for prompt engineering tasks."""

    def __init__(self, api_key: str, model: str = DEFAULT_MODEL):
        if not api_key or not api_key.strip():
            raise ValueError("OpenRouter API key is empty")
        self.api_key = api_key.strip()
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=self.api_key,
            default_headers={
                "HTTP-Referer": "http://localhost:8501",
                "X-Title": "Flow Reborn",
            },
        )
        self.model = model
        logger.info("LLMClient initialized: model=%s key_len=%d", model, len(self.api_key))

    def _chat(self, system: str, user: str, temperature: float = 0.7) -> str:
        """Single-turn chat completion."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
        )
        return response.choices[0].message.content

    # ── style-guided prompt generation (the core function) ─────────

    def generate_veo_prompt(
        self,
        metaprompt: str,
        scene_description: str,
        previous_motion_context: str | None = None,
        aspect_ratio: str = "16:9",
        duration_seconds: int = 8,
    ) -> tuple[str, str]:
        """Rewrite a user's scene description into a Veo-optimized prompt
        that follows the metaprompt's style conventions.

        The metaprompt acts as a style guide — it defines the format, vocabulary,
        and types of information to include in every prompt.

        Args:
            metaprompt: Style guide / template for prompt formatting
            scene_description: User's description of this specific scene
            previous_motion_context: Motion state from the previous clip's end
            aspect_ratio: Video aspect ratio
            duration_seconds: Clip duration

        Returns:
            (veo_prompt, motion_context) — the Veo-ready prompt and the motion
            state at the end of this clip (to carry forward)
        """
        motion_bridge = ""
        if previous_motion_context:
            motion_bridge = f"""MOTION CONTINUITY from previous clip ending:
The previous clip ends with this motion state:
"{previous_motion_context}"

The prompt MUST start from this motion state and continue naturally.
Describe how the camera movement carries forward — same speed, direction, or
a natural evolution of the motion (e.g., "Continuing the slow push-in, we now...")."""

        system = f"""You are a Veo 3.1 prompt engineer. Your job is to rewrite a user's scene description
into a polished Veo video generation prompt ({aspect_ratio}, {duration_seconds}s).

── METAPROMPT (Style Guide) ────────────────────────────────────────
This defines HOW prompts should be formatted. Follow it exactly:
{metaprompt}
──────────────────────────────────────────────────────────────────────

CRITICAL RULES:
1. Follow the metaprompt's format and style conventions exactly.
2. Use cinematic camera terminology Veo understands:
   - Shot types: dolly shot, zoom shot, pan shot, tracking shot, crane shot, aerial, POV, drone
   - Movement: slow push-in, smooth pull-back, gentle drift, sweeping, steady glide, orbiting
   - Speed: slow, gentle, steady, rapid, sweeping, creeping
   - Direction: forward, backward, left, right, upward, downward, through, into, toward
   - Lenses: wide-angle, macro, shallow focus, deep focus, telephoto
   - Lighting: golden hour, dramatic, backlighting, neon glow, ambient, chiaroscuro
3. Include the motion continuity bridge if provided.
4. Write a concise but vivid prompt (2-4 sentences).
5. Plain text only — NO markdown, NO quotes wrapping the whole prompt.

You MUST respond with ONLY valid JSON:
{{"prompt": "the Veo-optimized prompt text", "motion_context": "description of motion state at END of this clip — speed, direction, what the camera is approaching"}}"""

        user = f"""{motion_bridge}
USER'S SCENE DESCRIPTION:
{scene_description}

Generate the Veo prompt following the metaprompt style guide above.
Include motion_context describing the motion state at the END of this clip."""

        raw = self._chat(system, user, temperature=0.7)

        # Parse JSON response
        raw = raw.strip()
        if raw.startswith("```"):
            lines = raw.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            raw = "\n".join(lines)

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Fallback: try to find JSON in text
            import re
            match = re.search(r'\{.*\}', raw, re.DOTALL)
            if match:
                data = json.loads(match.group())
            else:
                # Last resort: treat the whole text as the prompt
                return raw, "steady forward motion"

        return data.get("prompt", raw), data.get("motion_context", "steady forward motion")

    # ── auto-planning (optional) ───────────────────────────────────

    def auto_plan_scenes(
        self,
        concept_description: str,
        num_scenes: int = 5,
        default_duration: int = 8,
        aspect_ratio: str = "16:9",
    ) -> ScenePlan:
        """Auto-generate a scene plan from a high-level concept.
        The user can then edit/add/remove scenes before generating.
        """
        system = f"""You are a cinematic video director. Break down a video concept
into individual {default_duration}-second scenes ({aspect_ratio}) for a continuous flythrough video.

For each scene provide:
- description: what the viewer sees (the user will edit this)
- duration_seconds: suggested clip length (4, 6, or 8)

Respond with ONLY valid JSON:
{{"overall_style": "brief style note", "scenes": [{{"scene_number": 1, "description": "...", "duration_seconds": {default_duration}}}, ...]}}"""

        raw = self._chat(system, f"Concept: {concept_description}\nCreate {num_scenes} scenes.", temperature=0.8)
        return self._parse_scene_plan(raw)

    # ── prompt enhancement (optional polish pass) ──────────────────

    def enhance_prompt(self, prompt: str, metaprompt: str = "") -> str:
        """Polish a prompt with more cinematic detail, optionally guided by metaprompt."""
        style_guide = f"\nStyle guide:\n{metaprompt}" if metaprompt else ""
        system = f"You improve video generation prompts by adding cinematic detail.{style_guide}\nReturn ONLY the improved prompt, no explanation."
        user = f"Enhance this Veo video prompt with more cinematic camera terminology and visual detail:\n\n{prompt}"
        return self._chat(system, user, temperature=0.6).strip()

    # ── helpers ────────────────────────────────────────────────────

    def _parse_scene_plan(self, raw: str) -> ScenePlan:
        """Parse LLM JSON output into a ScenePlan, with error recovery."""
        raw = raw.strip()
        if raw.startswith("```"):
            lines = raw.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            raw = "\n".join(lines)

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            import re
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group())
                except json.JSONDecodeError:
                    raise ValueError(f"Could not parse LLM output as JSON:\n{raw[:500]}")
            else:
                raise ValueError(f"No JSON found in LLM output:\n{raw[:500]}")

        scenes = []
        for s in data.get("scenes", []):
            scenes.append(Scene(
                scene_number=s.get("scene_number", len(scenes) + 1),
                description=s.get("description", ""),
                prompt="",  # Will be generated later
                motion_context="",  # Will be generated later
                duration_seconds=s.get("duration_seconds", 8),
            ))

        return ScenePlan(
            scenes=scenes,
            overall_style=data.get("overall_style", ""),
        )
