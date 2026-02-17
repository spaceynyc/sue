# SUE — Screen Understanding Engine

A local API server that gives AI agents structured screen understanding. Instead of raw pixel guessing, agents get fast OCR analysis with intelligent vision fallback — making computer-use automation reliable enough for real work.

## What It Does

SUE is a FastAPI server that:

1. **Analyzes screens** — Takes a screenshot, runs parallel OCR, returns a structured map of every text element with coordinates and confidence scores
2. **Executes plans autonomously** — Takes a list of steps (click, type, key combos, verify) and runs them without round-tripping back to the AI
3. **Falls back to vision** — When OCR can't find a target (small text, icons, complex UI), automatically asks GPT-4o to locate it
4. **Tracks screen state** — Delta scanning returns cached results in ~37ms when the screen hasn't changed

## Why

Current computer-use approaches are slow because every action requires:
- AI inference (8-15s) → screenshot → AI inference → click → repeat

A 5-step task takes 10+ round trips and 2+ minutes. SUE collapses that into **one API call**:
- AI plans once → SUE executes all steps → returns results

**Real-world result:** "Open Downloads and launch a spreadsheet" = 8 steps, 13.6 seconds, fully autonomous.

## Quick Start

```bash
# Install dependencies
python3 -m venv venv
source venv/bin/activate
pip install fastapi uvicorn opencv-python-headless pytesseract numpy scikit-image pyobjc-framework-Quartz

# Start the server
uvicorn main:app --port 7890

# Or use the CLI
./sue.sh start
```

## API

### `POST /analyze` — Scan a screenshot
```bash
curl -X POST http://localhost:7890/analyze \
  -H "Content-Type: application/json" \
  -d '{"image_path": "/tmp/screenshot.png"}'
```

Returns a structured screen map with regions, elements, coordinates, and confidence scores. Delta scans return cached results in ~37ms when the screen hasn't changed.

### `POST /execute` — Run an action plan
```bash
curl -X POST http://localhost:7890/execute \
  -H "Content-Type: application/json" \
  -d '{
    "plan": [
      {"action": "key", "key": "cmd+e"},
      {"action": "wait", "ms": 2000},
      {"action": "key", "key": "ctrl+l"},
      {"action": "type", "text": "shell:downloads"},
      {"action": "key", "key": "enter"},
      {"action": "wait", "ms": 2000},
      {"action": "click", "target": "My File.xlsx", "click_type": "double"}
    ]
  }'
```

#### Step Types

| Action | Description | Example |
|--------|-------------|---------|
| `click` | Find element by text, click it | `{"action": "click", "target": "Save"}` |
| `click` (double) | Double-click | `{"action": "click", "target": "file.xlsx", "click_type": "double"}` |
| `click_xy` | Click at coordinates | `{"action": "click_xy", "x": 400, "y": 300}` |
| `type` | Type text | `{"action": "type", "text": "hello world"}` |
| `key` | Key or combo | `{"action": "key", "key": "ctrl+l"}` |
| `scroll` | Scroll | `{"action": "scroll", "amount": -3}` |
| `wait` | Wait ms | `{"action": "wait", "ms": 1000}` |
| `verify` | Check text exists on screen | `{"action": "verify", "expect": "Success"}` |

#### Target Finding

When you use `click` with a `target`, SUE:
1. **OCR first** (~1s, free) — fuzzy text matching with OCR confusion handling (l↔1, O↔0, S↔5, B↔8)
2. **Vision fallback** (~3-4s, ~$0.001) — sends screenshot to GPT-4o if OCR fails

### `POST /diff` — Compare two screenshots
### `POST /verify` — Verify expected state
### `GET /state` — Current screen state
### `GET /health` — Server status

## CLI

```bash
./sue.sh analyze                    # Scan current screen
./sue.sh find "Downloads"           # Find element by text
./sue.sh execute '{"plan": [...]}'  # Run action plan
./sue.sh start                      # Start server
./sue.sh stop                       # Stop server
```

## Architecture

```
┌─────────────┐     ┌──────────────────────────┐
│  AI Agent   │────▶│  SUE (localhost:7890)     │
│  (planner)  │◀────│                            │
└─────────────┘     │  ┌──────────┐ ┌─────────┐ │
                    │  │ OCR      │ │ Vision  │ │
  One API call      │  │ (fast,   │ │ (GPT-4o │ │
  for N steps       │  │  free)   │ │  fallback│ │
                    │  └──────────┘ └─────────┘ │
                    │  ┌──────────┐ ┌─────────┐ │
                    │  │ CoreGfx  │ │ Delta   │ │
                    │  │ (mouse/  │ │ (37ms   │ │
                    │  │  keyboard│ │  cache)  │ │
                    │  └──────────┘ └─────────┘ │
                    └──────────────────────────┘
```

## Performance

| Operation | Time |
|-----------|------|
| Full OCR scan | ~1,000ms |
| Delta scan (unchanged) | ~37ms |
| Vision fallback | ~3,000-4,000ms |
| Click/type/key execution | ~200ms |
| **8-step autonomous plan** | **~13,600ms** |

## Requirements

- macOS (uses CoreGraphics/Quartz for input)
- Python 3.10+
- Tesseract OCR (`brew install tesseract`)
- OpenAI API key (for vision fallback): `export OPENAI_API_KEY=...`

## How It Works with Remote Desktops

SUE works great through Jump Desktop and other remote desktop apps. Key mappings:
- `cmd` → Windows key
- `alt` → Alt
- `ctrl` → Control

The engine sees whatever is on your Mac's screen — if that's a remote desktop window, it reads and controls the remote machine.

## License

MIT
