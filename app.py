"""
Flow Reborn — Streamlit web app for continuous flythrough video generation.

Workflow:
  1. Configure API keys + settings
  2. Set a metaprompt (style guide)
  3. Define scenes (manually or auto-plan)
  4. For each scene: LLM generates Veo prompt → you review → generate candidates → pick one
  5. Optional: extend approved clips
  6. Concatenate into final video
"""

import time
import logging
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
import os

from veo_client import VeoClient
from llm_client import LLMClient
from pipeline import Pipeline, ApprovedClip
from video_utils import check_ffmpeg

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── page config ────────────────────────────────────────────────────

st.set_page_config(
    page_title="Flow Reborn",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .candidate-card {
        border: 2px solid #333;
        border-radius: 8px;
        padding: 8px;
        margin: 4px;
        text-align: center;
    }
    .candidate-card.selected {
        border-color: #4CAF50;
        box-shadow: 0 0 8px rgba(76, 175, 80, 0.5);
    }
    .approved-badge {
        background: #4CAF50;
        color: white;
        padding: 4px 8px;
        border-radius: 4px;
        font-size: 0.8rem;
    }
    .scene-header {
        background: #1a1a2e;
        padding: 12px;
        border-radius: 8px;
        margin: 8px 0;
    }
</style>
""", unsafe_allow_html=True)

# ── session state init ─────────────────────────────────────────────

DEFAULTS = {
    "initialized": False,
    "phase": "config",
    "metaprompt": "",
    "saved_metaprompt": "",
    "session_dir": None,   # Per-session output folder (set on first scene plan)
    "scenes": [],
    "current_scene_idx": 0,
    "approved_clips": [],
    "current_veo_prompt": "",
    "previous_motion_context": None,
    "candidates": [],
    "candidate_thumbnails": [],
    "selected_candidate": None,
    "operation_name": None,  # For async Veo polling
    "gen_start_time": None,
    "extend_ops": {},
    "final_video_path": None,
    "config": {
        "google_api_key": os.getenv("GOOGLE_API_KEY", ""),
        "openrouter_api_key": os.getenv("OPENROUTER_API_KEY", ""),
        "openrouter_model": "anthropic/claude-sonnet-4",
        "veo_model": "veo-3.1-lite-generate-preview",
        "aspect_ratio": "16:9",
        "duration": 8,
        "resolution": "720p",
        "candidate_count": 1,
    },
}

for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val


def get_config(key):
    return st.session_state.config.get(key, DEFAULTS["config"].get(key))


def set_config(key, value):
    st.session_state.config[key] = value


def get_session_dir() -> str:
    """Get or create a unique per-session output directory.

    Each flythrough session gets its own timestamped folder so clips from
    different runs never mix together.
    """
    if not st.session_state.get("session_dir"):
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = Path("outputs") / f"session_{ts}"
        session_dir.mkdir(parents=True, exist_ok=True)
        st.session_state.session_dir = str(session_dir)
    return st.session_state.session_dir


# ── lazy pipeline init ─────────────────────────────────────────────

def get_pipeline() -> Pipeline | None:
    """Get or create the pipeline. Returns None if API keys not set."""
    google_key = get_config("google_api_key")
    or_key = get_config("openrouter_api_key")

    if not google_key or not or_key:
        return None

    veo = VeoClient(api_key=google_key, model=get_config("veo_model"))
    llm = LLMClient(api_key=or_key, model=get_config("openrouter_model"))

    return Pipeline(
        veo=veo,
        llm=llm,
        output_dir=get_session_dir(),
        candidate_count=get_config("candidate_count"),
        aspect_ratio=get_config("aspect_ratio"),
        default_duration=get_config("duration"),
        resolution=get_config("resolution"),
    )


# ── sidebar: configuration ─────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.header("⚙️ Configuration")

        with st.expander("🔑 API Keys", expanded=True):
            google_key = st.text_input(
                "Google AI API Key",
                value=get_config("google_api_key"),
                type="password",
                key="sidebar_google_key",
                help="Get one at https://aistudio.google.com/apikey",
            )
            if google_key != get_config("google_api_key"):
                set_config("google_api_key", google_key)

            or_key = st.text_input(
                "OpenRouter API Key",
                value=get_config("openrouter_api_key"),
                type="password",
                key="sidebar_or_key",
                help="Get one at https://openrouter.ai/keys",
            )
            if or_key != get_config("openrouter_api_key"):
                set_config("openrouter_api_key", or_key)

        with st.expander("🎥 Veo Settings", expanded=False):
            veo_models = {
                "veo-3.1-generate-preview": "Veo 3.1 (best quality)",
                "veo-3.1-fast-generate-preview": "Veo 3.1 Fast (faster)",
                "veo-3.1-lite-generate-preview": "Veo 3.1 Lite (cheapest)",
            }
            current_veo = get_config("veo_model")
            veo_choice = st.selectbox(
                "Veo Model",
                options=list(veo_models.keys()),
                format_func=lambda m: veo_models[m],
                index=list(veo_models.keys()).index(current_veo) if current_veo in veo_models else 0,
                key="sidebar_veo_model",
            )
            set_config("veo_model", veo_choice)

            # Warn about Lite limitations
            if "lite" in veo_choice:
                st.caption("⚠️ Veo 3.1 Lite: no 4K, no video extension")

            aspect = st.selectbox(
                "Aspect Ratio",
                ["16:9", "9:16"],
                index=0 if get_config("aspect_ratio") == "16:9" else 1,
                key="sidebar_aspect",
            )
            set_config("aspect_ratio", aspect)

            dur = st.selectbox(
                "Default Duration (seconds)",
                [4, 6, 8],
                index=[4, 6, 8].index(get_config("duration")),
                key="sidebar_duration",
            )
            set_config("duration", dur)

            res = st.selectbox(
                "Resolution",
                ["720p", "1080p"],
                index=0 if get_config("resolution") == "720p" else 1,
                key="sidebar_resolution",
            )
            set_config("resolution", res)

            count = st.slider(
                "Candidates per round",
                min_value=1, max_value=4,
                value=get_config("candidate_count"),
                key="sidebar_candidate_count",
            )
            set_config("candidate_count", count)

        with st.expander("🧠 LLM Settings", expanded=False):
            model = st.text_input(
                "OpenRouter Model",
                value=get_config("openrouter_model"),
                key="sidebar_llm_model",
            )
            set_config("openrouter_model", model)

        st.divider()

        # Quick stats
        st.caption(f"Scenes defined: {len(st.session_state.scenes)}")
        st.caption(f"Clips approved: {len(st.session_state.approved_clips)}")
        st.caption(f"Current scene: {st.session_state.current_scene_idx + 1}")

        # Reset button
        if st.button("🔄 Reset Pipeline", use_container_width=True, key="sidebar_reset"):
            for key in list(st.session_state.keys()):
                if key not in ("config",):
                    del st.session_state[key]
            st.session_state.update({
                "phase": "metaprompt",
                "metaprompt": "",
                "scenes": [],
                "current_scene_idx": 0,
                "approved_clips": [],
            })
            st.rerun()


# ── phase: metaprompt ──────────────────────────────────────────────

METAPROMPT_PRESETS = {
    "✏️ Custom (write your own)": "",
    "🎬 Cinematic 5-Part Formula": """PROMPT FORMAT — Every Veo prompt must follow this 5-part structure:

[Cinematography] + [Subject] + [Action] + [Context] + [Style & Ambiance]

1. Cinematography: Camera movement, angle, lens choice. Use professional terms.
2. Subject: Specific details on what is shown (characters, objects, scenery).
3. Action: Movement, interaction, what is happening.
4. Context: Location, lighting, time of day, atmosphere.
5. Style & Ambiance: Aesthetic, mood, film stock, artistic style.

CINEMATOGRAPHIC VOCABULARY — Use these terms for precise Veo control:

Angles: Eye-level, Low-angle, High-angle, Bird's-eye, Worm's-eye, Dutch angle, Over-the-shoulder, POV
Shot Sizes: Extreme Close-up, Close-up, Medium shot, Wide/Establishing shot
Movements: Static, Pan, Tilt, Dolly, Truck, Pedestal, Crane, Tracking shot, Whip pan, Arc shot, Handheld
Lens: Wide-angle, Telephoto, Shallow depth of field, Deep focus, Rack focus, Dolly zoom

VISUAL STYLE:
Lighting: Natural (golden hour, overcast), Artificial (neon, fluorescent), Cinematic (Rembrandt, chiaroscuro, volumetric rays)
Tone: Melancholic, suspenseful, euphoric, gritty, ethereal, serene, ominous
Art Styles: Photorealistic (8k, raw), Cinematic (35mm film grain), Animation (Claymation, Anime, Watercolor)

FORMAT RULES:
- Keep prompts concise: 2-4 sentences maximum
- Start with camera motion and angle
- Include lighting and atmosphere in every prompt
- No markdown, no quotes wrapping the prompt
- If continuing from a previous clip, motion must flow naturally from the previous motion state

NEGATIVE PROMPT PATTERNS (concepts to avoid):
distortion, blurry, low quality, text overlay, bad composition, jittery camera""",
    "🔬 Technical / Abstract": """PROMPT FORMAT:

[Camera/Motion] + [Subject/Form] + [Transformation] + [Atmosphere] + [Style]

Focus on geometric precision, clean compositions, and controlled camera movement.
Use terms like: macro lens, shallow depth of field, precision tracking, clean lines.

PREFERRED VOCABULARY:
Movements: Slow dolly, precision tracking, controlled arc, smooth crane
Angles: Eye-level, Bird's-eye, POV
Lens: Macro, Telephoto, Deep focus
Lighting: Clean studio, volumetric, ambient
Style: Photorealistic, 8k, raw, high contrast, minimal

FORMAT RULES:
- 2-3 sentences, technical and precise
- Start with lens and camera movement
- Describe subject with geometric/scientific precision
- Specify exact lighting conditions""",
    "🌿 Nature / Organic": """PROMPT FORMAT:

[Movement through environment] + [Natural subject] + [Organic action] + [Atmosphere/Lighting] + [Mood]

Focus on natural beauty, organic forms, flowing motion. Evoke wonder and immersion.

PREFERRED VOCABULARY:
Movements: Gentle drift, sweeping aerial, slow push-in, floating, gliding
Angles: Wide establishing, Close-up macro, POV, Bird's-eye
Lens: Wide-angle for scale, Macro for detail, Deep focus
Lighting: Golden hour, dappled sunlight, overcast soft light, bioluminescent
Style: Photorealistic, ethereal, painterly, documentary

FORMAT RULES:
- 2-4 sentences
- Start with the type of environmental movement
- Describe the natural subject with sensory detail
- End with mood and lighting quality""",
}

def render_metaprompt():
    st.title("🎬 Flow Reborn")
    st.caption("Continuous flythrough video generator — Veo 3.1 + OpenRouter")

    st.markdown("### Step 1: Define your Metaprompt (Style Guide)")

    st.markdown("""
The **metaprompt** is a style guide that defines HOW every clip prompt should be formatted.
It ensures consistency across all scenes. The LLM will rewrite each of your scene
descriptions to follow this style guide.
""")

    # Preset selector
    preset_names = list(METAPROMPT_PRESETS.keys())
    selected_preset = st.selectbox(
        "Choose a preset (or write your own)",
        preset_names,
        key="metaprompt_preset_selector",
    )

    # Load preset if changed — update the text area's session state directly
    preset_content = METAPROMPT_PRESETS.get(selected_preset, "")
    if "last_preset" not in st.session_state:
        st.session_state.last_preset = None

    if selected_preset != st.session_state.last_preset and preset_content:
        st.session_state.metaprompt = preset_content
        st.session_state.last_preset = selected_preset

    st.text_area(
        "Metaprompt (Style Guide)",
        key="metaprompt",
        height=280,
        placeholder="Write your own style guide, or select a preset above...",
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("Save & Continue →", type="primary", use_container_width=True):
            current = st.session_state.metaprompt.strip()
            if not current:
                st.error("Please enter a metaprompt.")
            else:
                st.session_state.saved_metaprompt = current
                st.session_state.phase = "plan"
                st.rerun()


# ── phase: scene planning ──────────────────────────────────────────

def render_plan():
    st.title("🎬 Flow Reborn")
    mp = st.session_state.get("saved_metaprompt", "")
    st.caption(f"Metaprompt: *{mp[:100]}{'...' if len(mp) > 100 else ''}*")

    st.markdown("### Step 2: Define Your Scenes")

    # Auto-plan option
    with st.expander("🤖 Auto-plan from concept (optional)", expanded=False):
        concept = st.text_area(
            "Describe your video concept",
            placeholder="A journey through a cyberpunk city, transitioning into a bioluminescent forest...",
            height=80,
            key="auto_plan_concept",
        )
        num = st.slider("Number of scenes", 2, 10, 5, key="auto_plan_num")
        if st.button("Generate Scene Plan", key="auto_plan_btn"):
            pipeline = get_pipeline()
            if pipeline and concept.strip():
                pipeline.state.metaprompt = st.session_state.get("saved_metaprompt", "")
                with st.spinner("Generating scene plan..."):
                    scenes = pipeline.auto_plan(concept, num)
                st.session_state.scenes = [
                    {"number": s.scene_number, "description": s.description, "duration": s.duration_seconds}
                    for s in scenes
                ]
                st.rerun()

    st.divider()

    # Scene list
    st.markdown("#### Scenes")

    if not st.session_state.scenes:
        st.info("No scenes yet. Add one below or use auto-plan above.")

    # Display existing scenes
    scenes_to_remove = []
    for i, scene in enumerate(st.session_state.scenes):
        with st.container():
            cols = st.columns([0.1, 0.7, 0.1, 0.1])
            with cols[0]:
                st.markdown(f"**#{i+1}**")
            with cols[1]:
                desc = st.text_area(
                    f"Scene {i+1}",
                    value=scene["description"],
                    height=68,
                    key=f"scene_desc_{i}",
                    label_visibility="collapsed",
                )
                # Update on change
                if desc != scene["description"]:
                    st.session_state.scenes[i]["description"] = desc
            with cols[2]:
                dur = st.selectbox(
                    "Duration",
                    [4, 6, 8],
                    index=[4, 6, 8].index(scene.get("duration", 8)),
                    key=f"scene_dur_{i}",
                    label_visibility="collapsed",
                )
                st.session_state.scenes[i]["duration"] = dur
            with cols[3]:
                if st.button("🗑️", key=f"del_scene_{i}", help="Remove this scene"):
                    scenes_to_remove.append(i)

    # Remove scenes (outside the loop to avoid index issues)
    for i in sorted(scenes_to_remove, reverse=True):
        st.session_state.scenes.pop(i)

    # Add new scene
    st.divider()
    new_desc = st.text_input("New scene description", key="new_scene_desc",
                             placeholder="Describe what happens in this scene...")
    new_dur = st.selectbox("Duration", [4, 6, 8], index=2, key="new_scene_dur")
    if st.button("➕ Add Scene", use_container_width=True):
        if new_desc.strip():
            st.session_state.scenes.append({
                "number": len(st.session_state.scenes),
                "description": new_desc.strip(),
                "duration": new_dur,
            })
            st.rerun()

    # Navigation
    st.divider()
    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        if st.button("← Back to Metaprompt", use_container_width=True):
            st.session_state.phase = "metaprompt"
            st.rerun()
    with col3:
        if st.button("Start Generating →", type="primary", use_container_width=True,
                     disabled=len(st.session_state.scenes) == 0):
            st.session_state.current_scene_idx = 0
            st.session_state.approved_clips = []
            st.session_state.previous_motion_context = None
            st.session_state.phase = "prompt_review"
            st.rerun()


# ── phase: prompt review ───────────────────────────────────────────

def render_prompt_review():
    pipeline = get_pipeline()
    if pipeline is None:
        st.error("API keys not configured.")
        return

    pipeline.state.metaprompt = st.session_state.get("saved_metaprompt", "")
    pipeline.state.previous_motion_context = st.session_state.previous_motion_context

    idx = st.session_state.current_scene_idx
    scene = st.session_state.scenes[idx] if idx < len(st.session_state.scenes) else None

    st.title(f"🎬 Scene {idx + 1} of {len(st.session_state.scenes)}")
    mp = st.session_state.get("saved_metaprompt", "")
    st.caption(f"Metaprompt: *{mp[:80]}...*")

    # Show progress
    progress = idx / max(len(st.session_state.scenes), 1)
    st.progress(progress, text=f"Scene {idx + 1}/{len(st.session_state.scenes)}")

    if scene is None:
        st.session_state.phase = "complete"
        st.rerun()
        return

    # Scene description
    st.markdown("#### Your Scene Description")
    st.info(scene["description"])

    # Show motion continuity if not first scene
    if st.session_state.previous_motion_context:
        st.markdown("#### 🔄 Motion Continuity")
        st.caption(f"Previous clip ended with: *{st.session_state.previous_motion_context}*")

    # Generate prompt button
    if not st.session_state.current_veo_prompt:
        if st.button("✨ Generate Veo Prompt from Description", type="primary"):
            with st.spinner("LLM is rewriting your description using the metaprompt style..."):
                pipeline.state.scenes = []
                from llm_client import Scene
                for s in st.session_state.scenes:
                    pipeline.state.scenes.append(Scene(
                        scene_number=s["number"],
                        description=s["description"],
                        prompt="",
                        motion_context="",
                        duration_seconds=s.get("duration", 8),
                    ))
                pipeline.state.current_scene_idx = idx

                try:
                    prompt = pipeline.generate_prompt_for_current_scene()
                    st.session_state.current_veo_prompt = prompt
                    # Save motion_context
                    sc = pipeline.state.scenes[idx]
                    st.session_state[f"motion_ctx_{idx}"] = sc.motion_context
                except Exception as e:
                    st.error(f"Failed to generate prompt: {e}")
                    return
                st.rerun()

    # Show and edit the Veo prompt
    if st.session_state.current_veo_prompt:
        st.markdown("#### ✏️ Veo Prompt (editable)")

        cols = st.columns([0.85, 0.15])
        with cols[0]:
            edited_prompt = st.text_area(
                "Veo Prompt",
                value=st.session_state.current_veo_prompt,
                height=120,
                key="veo_prompt_edit",
                label_visibility="collapsed",
            )
        with cols[1]:
            st.caption("Edit if needed, then generate.")
            if st.button("🔄 Regenerate", use_container_width=True, key="regen_prompt"):
                st.session_state.current_veo_prompt = ""
                st.rerun()

        if edited_prompt != st.session_state.current_veo_prompt:
            st.session_state.current_veo_prompt = edited_prompt

        # Motion context preview
        mc_key = f"motion_ctx_{idx}"
        if mc_key in st.session_state:
            st.caption(f"Motion context (carried to next clip): *{st.session_state[mc_key]}*")

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            if st.button("← Back to Scenes", use_container_width=True):
                st.session_state.current_veo_prompt = ""
                st.session_state.phase = "plan"
                st.rerun()
        with col2:
            if st.button("🎥 Generate Videos →", type="primary", use_container_width=True):
                st.session_state.phase = "generating"
                st.session_state.gen_start_time = time.time()
                st.rerun()


# ── phase: generating (Veo polling) ────────────────────────────────

def render_generating():
    pipeline = get_pipeline()
    if pipeline is None:
        st.error("API keys missing")
        st.session_state.phase = "config"
        st.rerun()
        return

    idx = st.session_state.current_scene_idx
    total = len(st.session_state.scenes)
    scene = st.session_state.scenes[idx] if idx < total else None
    cand_count = get_config("candidate_count")

    st.title(f"🎥 Generating Scene {idx + 1} of {total}")
    st.progress(idx / max(total, 1), text=f"Scene {idx + 1}/{total}")

    st.markdown("#### Prompt:")
    st.code(st.session_state.current_veo_prompt[:300])

    # Init tracking state
    if "gen_round" not in st.session_state:
        st.session_state.gen_round = 0
        st.session_state.gen_op = None
        st.session_state.gen_start = None
        st.session_state.gen_candidates = []

    # ── submit next round if needed ──────────────────────────────────
    if st.session_state.gen_op is None and st.session_state.gen_round < cand_count:
        _sync_pipeline_state(pipeline)

        dur = scene.get("duration", get_config("duration"))
        cand_dir = Path(get_session_dir()) / f"scene_{idx:02d}"
        cand_dir.mkdir(parents=True, exist_ok=True)
        round_dir = cand_dir / f"round_{st.session_state.gen_round}"
        round_dir.mkdir(parents=True, exist_ok=True)

        prompt = st.session_state.current_veo_prompt
        last_frame = None
        if st.session_state.approved_clips:
            last_frame = Path(st.session_state.approved_clips[-1]["last_frame_path"])

        try:
            if last_frame and last_frame.exists():
                operation = pipeline.veo.generate_from_image(
                    prompt=prompt,
                    image_path=last_frame,
                    aspect_ratio=get_config("aspect_ratio"),
                    duration_seconds=dur,
                    resolution=get_config("resolution"),
                    number_of_videos=1,
                )
            else:
                operation = pipeline.veo.generate_from_text(
                    prompt=prompt,
                    aspect_ratio=get_config("aspect_ratio"),
                    duration_seconds=dur,
                    resolution=get_config("resolution"),
                    number_of_videos=1,
                )
            st.session_state.gen_op = operation
            st.session_state.gen_start = time.time()
        except Exception as e:
            st.error(f"Failed to submit generation: {e}")
            if st.button("← Back to Prompt"):
                _clear_gen_state()
                st.session_state.phase = "prompt_review"
                st.rerun()
            return

    # ── poll current operation ──────────────────────────────────────
    if st.session_state.gen_op is not None:
        try:
            op = pipeline.veo.poll_operation(st.session_state.gen_op)
        except Exception as e:
            st.error(f"Polling error: {e}")
            _clear_gen_state()
            return

        elapsed = time.time() - st.session_state.gen_start

        if op.done:
            if op.error:
                st.error(f"Generation failed: {op.error}")
                _clear_gen_state()
                return

            # Download this candidate
            cand_dir = Path(get_session_dir()) / f"scene_{idx:02d}"
            round_dir = cand_dir / f"round_{st.session_state.gen_round}"
            try:
                paths = pipeline.veo.download_videos(op, round_dir)
                if paths:
                    target = cand_dir / f"candidate_{st.session_state.gen_round}.mp4"
                    paths[0].rename(target)
                    st.session_state.gen_candidates.append(str(target))
                else:
                    st.warning(f"Download returned no files for round {st.session_state.gen_round + 1}")
            except Exception as e:
                st.error(f"Download failed: {e}")

            # Advance to next round or finish
            st.session_state.gen_round += 1
            st.session_state.gen_op = None
            st.session_state.gen_start = None

            if st.session_state.gen_round >= cand_count:
                # All done
                st.session_state.candidates = st.session_state.gen_candidates
                st.session_state.phase = "candidate_review"
                _clear_gen_state()
            st.rerun()
        else:
            # Still generating — show progress
            mins = int(elapsed // 60)
            secs = int(elapsed % 60)
            round_num = st.session_state.gen_round + 1

            status = st.empty()
            with status.container():
                st.markdown(f"""
                <div style="padding: 20px; text-align: center;">
                    <h3>⏳ Generating candidate {round_num} of {cand_count}</h3>
                    <p style="font-size: 1.2em; color: #888;">Elapsed: {mins}m {secs}s</p>
                    <p style="color: #666;">Veo 3.1 is rendering your video — this typically takes 30-120 seconds</p>
                </div>
                """, unsafe_allow_html=True)
                st.progress(min(elapsed / 90, 0.95), text=f"Waiting for Veo...")

            # Auto-refresh
            time.sleep(8)
            st.rerun()

    # If we somehow have no op and rounds exhausted, show status
    if st.session_state.gen_round >= cand_count:
        st.session_state.candidates = st.session_state.gen_candidates
        st.session_state.phase = "candidate_review"
        _clear_gen_state()
        st.rerun()


def _clear_gen_state():
    """Reset generation tracking state."""
    for key in ("gen_round", "gen_op", "gen_start", "gen_candidates"):
        if key in st.session_state:
            del st.session_state[key]


# ── phase: candidate review ────────────────────────────────────────

def render_candidate_review():
    idx = st.session_state.current_scene_idx

    st.title(f"✅ Select Candidate — Scene {idx + 1}")
    st.progress(idx / max(len(st.session_state.scenes), 1),
                text=f"Scene {idx + 1}/{len(st.session_state.scenes)}")

    candidates = st.session_state.candidates
    if not candidates:
        st.error("No candidates generated.")
        if st.button("← Back to Prompt"):
            st.session_state.phase = "prompt_review"
            st.rerun()
        return

    st.markdown(f"**{len(candidates)} candidates** generated. Select the best one.")

    # Display candidates in a grid
    cols = st.columns(min(len(candidates), 4))

    # Initialize selection
    if "selected_candidate" not in st.session_state:
        st.session_state.selected_candidate = None

    for i, cand_path in enumerate(candidates):
        with cols[i % len(cols)]:
            is_selected = st.session_state.selected_candidate == i
            border = "3px solid #4CAF50" if is_selected else "1px solid #555"

            st.video(cand_path)

            # Show thumbnail if available
            thumb_key = f"thumb_scene_{idx}_{i}"
            if i < len(st.session_state.get("candidate_thumbnails", [])):
                thumb_path = st.session_state.candidate_thumbnails[i]
                if Path(thumb_path).exists():
                    st.image(thumb_path, width=200)

            if st.button(f"Select #{i+1}", key=f"select_cand_{i}",
                        type="primary" if is_selected else "secondary",
                        use_container_width=True):
                st.session_state.selected_candidate = i

    # Actions
    st.divider()
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("← Back to Prompt", use_container_width=True):
            st.session_state.phase = "prompt_review"
            st.session_state.candidates = []
            st.session_state.selected_candidate = None
            st.rerun()

    with col2:
        if st.button("🔄 Regenerate (New Batch)", use_container_width=True):
            st.session_state.phase = "generating"
            st.session_state.gen_start_time = time.time()
            st.session_state.candidates = []
            st.session_state.selected_candidate = None
            st.rerun()

    with col3:
        if st.button("✅ Approve Selected", type="primary", use_container_width=True,
                     disabled=st.session_state.selected_candidate is None):
            sel = st.session_state.selected_candidate
            pipeline = get_pipeline()
            if pipeline and sel is not None:
                _sync_pipeline_state(pipeline)
                # Set candidates in pipeline state
                pipeline.state.candidates = [Path(p) for p in candidates]
                pipeline.state.current_veo_prompt = st.session_state.current_veo_prompt
                # Load motion context
                mc_key = f"motion_ctx_{idx}"
                if mc_key in st.session_state:
                    pipeline.state.scenes[idx].motion_context = st.session_state[mc_key]

                clip = pipeline.approve_candidate(sel)
                st.session_state.approved_clips.append({
                    "scene_idx": clip.scene_idx,
                    "video_path": str(clip.video_path),
                    "last_frame_path": str(clip.last_frame_path),
                    "prompt": clip.veo_prompt,
                    "motion_context": clip.motion_context,
                    "original_path": str(clip.original_path) if clip.original_path else str(clip.video_path),
                })
                st.session_state.previous_motion_context = clip.motion_context
                st.session_state.current_scene_idx += 1
                st.session_state.current_veo_prompt = ""
                st.session_state.candidates = []
                st.session_state.selected_candidate = None

                if st.session_state.current_scene_idx >= len(st.session_state.scenes):
                    st.session_state.phase = "complete"
                else:
                    st.session_state.phase = "prompt_review"
                st.rerun()


# ── phase: complete ────────────────────────────────────────────────

def render_complete():
    st.title("🎉 Flythrough Complete!")

    approved = st.session_state.approved_clips

    if not approved:
        st.warning("No clips approved.")
        if st.button("← Back to Scenes"):
            st.session_state.phase = "plan"
            st.rerun()
        return

    st.markdown(f"**{len(approved)} scenes** approved and ready to concatenate.")

    # Show approved clips timeline
    st.markdown("#### 📋 Approved Clips")
    for i, clip in enumerate(approved):
        with st.container():
            cols = st.columns([0.05, 0.85, 0.1])
            with cols[0]:
                st.markdown(f"**{i+1}**")
            with cols[1]:
                st.video(clip["video_path"])
                st.caption(f"Prompt: {clip['prompt'][:150]}...")
            with cols[2]:
                st.caption(f"Scene {clip['scene_idx']+1}")

    # Build final video
    st.divider()
    st.markdown("### 🎞️ Final Video")

    if st.button("🔧 Build Final Video", type="primary"):
        pipeline = get_pipeline()
        if pipeline:
            # Reconstruct pipeline state
            _sync_pipeline_state(pipeline)
            pipeline.state.approved_clips = []
            from pipeline import ApprovedClip as AC
            for clip in approved:
                pipeline.state.approved_clips.append(AC(
                    scene_idx=clip["scene_idx"],
                    video_path=Path(clip["video_path"]),
                    last_frame_path=Path(clip["last_frame_path"]),
                    veo_prompt=clip["prompt"],
                    motion_context=clip.get("motion_context", ""),
                    original_path=Path(clip.get("original_path", clip["video_path"])),
                ))

            with st.spinner("🔧 Concatenating clips with ffmpeg..."):
                try:
                    final_path = pipeline.build_final_video()
                    st.session_state.final_video_path = str(final_path)
                    st.success(f"✅ Final video built! ({final_path.stat().st_size / 1024 / 1024:.1f} MB)")
                except Exception as e:
                    st.error(f"Failed to build final video: {e}")

    # Show final video
    if st.session_state.final_video_path:
        final = Path(st.session_state.final_video_path)
        if final.exists():
            st.success(f"Final video: {final.name} ({final.stat().st_size / 1024 / 1024:.1f} MB)")
            st.video(str(final))

            with open(final, "rb") as f:
                st.download_button(
                    "⬇️ Download Final Video",
                    f,
                    file_name=final.name,
                    mime="video/mp4",
                    use_container_width=True,
                )

    # Restart
    if st.button("🔄 Start New Flythrough", use_container_width=True):
        for key in list(st.session_state.keys()):
            if key not in ("config",):
                del st.session_state[key]
        st.session_state.update({
            "phase": "metaprompt",
            "metaprompt": "",
            "saved_metaprompt": "",
            "session_dir": None,
            "scenes": [],
            "current_scene_idx": 0,
            "approved_clips": [],
            "final_video_path": None,
        })
        st.rerun()


# ── helpers ────────────────────────────────────────────────────────

def _sync_pipeline_state(pipeline: Pipeline):
    """Sync Streamlit session state into the pipeline object."""
    pipeline.state.output_dir = Path(get_session_dir())
    pipeline.state.metaprompt = st.session_state.get("saved_metaprompt", "")
    pipeline.state.previous_motion_context = st.session_state.previous_motion_context
    pipeline.state.current_scene_idx = st.session_state.current_scene_idx

    # Rebuild scenes
    from llm_client import Scene
    pipeline.state.scenes = []
    for s in st.session_state.scenes:
        sc = Scene(
            scene_number=s["number"],
            description=s["description"],
            prompt="",
            motion_context="",
            duration_seconds=s.get("duration", 8),
        )
        # Restore motion context if available
        mc_key = f"motion_ctx_{s['number']}"
        if mc_key in st.session_state:
            sc.motion_context = st.session_state[mc_key]
        pipeline.state.scenes.append(sc)


# ── main ───────────────────────────────────────────────────────────

def main():
    render_sidebar()

    # Check ffmpeg
    if "ffmpeg_ok" not in st.session_state:
        st.session_state.ffmpeg_ok = check_ffmpeg()

    if not st.session_state.ffmpeg_ok:
        st.error("⚠️ ffmpeg not found! Install it: `sudo apt install ffmpeg`")
        return

    # Check API keys
    if not get_config("google_api_key") or not get_config("openrouter_api_key"):
        st.warning("⚠️ Configure API keys in the sidebar to get started.")
        st.session_state.phase = "config"
        return

    # Auto-transition out of config when keys are present
    if st.session_state.phase == "config":
        st.session_state.phase = "metaprompt"

    # Route to current phase
    phase = st.session_state.phase

    if phase == "metaprompt":
        render_metaprompt()
    elif phase == "plan":
        render_plan()
    elif phase == "prompt_review":
        render_prompt_review()
    elif phase == "generating":
        render_generating()
    elif phase == "candidate_review":
        render_candidate_review()
    elif phase == "complete":
        render_complete()
    else:
        st.session_state.phase = "config"
        st.rerun()


if __name__ == "__main__":
    main()
