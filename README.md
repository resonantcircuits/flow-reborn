# Flow Reborn 🎬

A Python web app for creating continuous flythrough/zoom videos using Google's Veo 3.1 and OpenRouter.

**Rebuilds the functionality of Google's Flow application** — but with accurate last-frame extraction, automated motion continuity, integrated metaprompt styling, and per-clip approval.

## How It Works

```
Metaprompt (style guide)
    ↓
Define scenes (manually or auto-plan)
    ↓
For each scene:
  ┌─ User writes scene description
  ├─ LLM rewrites it using metaprompt style + motion continuity
  ├─ User reviews & edits the Veo prompt
  ├─ Veo generates 1-4 candidate videos
  ├─ User selects the best one (or regenerates)
  ├─ Last frame extracted (accurately!)
  └─ Motion context carried forward to next scene
    ↓
Concatenate all approved clips → final flythrough video
```

## Setup

```bash
cd flow-reborn
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

## Configuration

You need two API keys:

1. **Google AI API key** — for Veo 3.1 video generation  
   Get one at https://aistudio.google.com/apikey

2. **OpenRouter API key** — for LLM prompt rewriting  
   Get one at https://openrouter.ai/keys

Set them in a `.env` file or enter them in the sidebar:

```bash
GOOGLE_API_KEY=your_key_here
OPENROUTER_API_KEY=your_key_here
```

## Running

```bash
streamlit run app.py
```

Opens at http://localhost:8501

## Key Features

- **Metaprompt style guide** — defines prompt format once, applied consistently across all scenes
- **Per-scene prompting** — you write scene descriptions; LLM rewrites them to match your style
- **Motion continuity** — previous clip's motion state is automatically carried forward
- **Accurate last-frame extraction** — uses ffmpeg `-sseof` for exact frame, no stuttery joins
- **1-4 candidates per round** — configurable; regenerate if none are good
- **Clip extension** — extend individual clips 1-2x for longer sequences
- **Manual approval** — you pick which candidate becomes part of the chain

## Architecture

```
flow-reborn/
├── app.py              # Streamlit UI (all phases)
├── pipeline.py         # Core orchestration
├── veo_client.py       # Google Veo 3.1 API wrapper
├── llm_client.py       # OpenRouter prompt engineering
├── video_utils.py      # FFmpeg operations
├── requirements.txt
└── outputs/            # Generated videos & frames
```

## Requirements

- Python 3.12+
- ffmpeg (`sudo apt install ffmpeg`)
- Streamlit
- Google GenAI SDK
- OpenAI SDK (for OpenRouter)
