# Basketball Player Tracking & Jersey Recognition

> Post-production highlight clip processor — detects players, ignores crowd,
> reads jersey numbers, matches roster, renders overlays.
>
> Built on top of [autonomous-uav-vision-system](https://github.com/devderev/autonomous-uav-vision-system)

---

## Pipeline overview

```
Input clip (10–15 s)
       │
       ▼
┌─────────────────────────────────────────────────────────┐
│  Phase 1 — Detect & Filter                              │
│                                                         │
│  YOLOv8  ──► Court polygon test  ──► Height filter      │
│  (person     (foot-point inside      (bbox < 110 px     │
│   only)       court zone?)            → crowd drop)     │
│                    │                                    │
│                    ▼                                    │
│             ByteTrack  →  stable player IDs             │
└─────────────────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────────────┐
│  Phase 2 — Jersey OCR  (every 3rd frame)                │
│                                                         │
│  Crop torso (15–55% of bbox height)                     │
│       │                                                 │
│  CLAHE + adaptive threshold                             │
│       │                                                 │
│  PaddleOCR  →  digits only, 1–2 chars                   │
│       │                                                 │
│  NumberVoter  →  confidence-weighted vote per ID        │
│                  locks in when score ≥ 3.0              │
└─────────────────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────────────┐
│  Phase 3 — Render                                       │
│                                                         │
│  jersey number  →  roster.json  →  "#12 Jayden Smith"   │
│                                                         │
│  draw bbox + label per player → write frame → MP4       │
└─────────────────────────────────────────────────────────┘
```

---

## Crowd / tribune filtering — two layers

| Layer | Method | What it removes |
|---|---|---|
| 1 | Court polygon (foot-point test) | Everyone in the stands, bench area, coaches |
| 2 | Min height filter (≥ 110 px) | Distant / small detections near court edge |

Calibrate the polygon **once per camera angle** — takes ~2 minutes.

---

## Quick start

### 1. Install

```bash
git clone https://github.com/YOUR_USERNAME/basketball-tracker.git
cd basketball-tracker
pip install -r requirements.txt
```

### 2. Edit your roster

```bash
# Edit data/roster.json with your team's players
nano data/roster.json
```

```json
{
  "12": {"name": "Jayden Smith", "position": "PG", "team": "Home"},
  "4":  {"name": "Marcus Lee",   "position": "SF", "team": "Home"}
}
```

### 3. Calibrate court polygon (once per camera angle)

```bash
python scripts/pick_court_polygon.py data/test_inputs/clip.mp4
```

- Left-click 6–10 points around the **court boundary**
- Press **S** to save → `data/court_polygon.json`

### 4. Run

```bash
python basketball_demo.py \
  --input  data/test_inputs/clip.mp4 \
  --output outputs/result.mp4
```

### 5. Debug mode (see polygon + OCR confidence)

```bash
python basketball_demo.py --input clip.mp4 --debug --preview
```

---

## All options

```
--input      PATH   Input video clip (required)
--output     PATH   Output video path (default: outputs/basketball_result.mp4)
--roster     PATH   Roster JSON (default: data/roster.json)
--polygon    PATH   Court polygon JSON (default: data/court_polygon.json)
--no-polygon        Disable polygon, use size filter only
--debug             Overlay court zone + show OCR confidence scores
--preview           Open live preview window (press Q to quit)
```

---

## Project structure

```
basketball-tracker/
├── basketball_demo.py          ← main entrypoint
│
├── inference/
│   ├── court_mask.py           ← polygon zone + size filter  ★ NEW
│   ├── tracker.py              ← ByteTrack wrapper           ★ NEW
│   ├── jersey_cropper.py       ← torso ROI crop              ★ NEW
│   ├── ocr_reader.py           ← PaddleOCR + preprocessing   ★ NEW
│   ├── number_voter.py         ← confidence voting per ID    ★ NEW
│   └── visualizer.py           ← draw boxes + labels         adapted
│
├── roster/
│   └── roster.py               ← JSON roster lookup          ★ NEW
│
├── scripts/
│   └── pick_court_polygon.py   ← one-time calibration tool   ★ NEW
│
├── data/
│   ├── roster.json             ← your team roster
│   └── court_polygon.json      ← saved after calibration
│
└── outputs/                    ← rendered clips go here
```

---

## Tuning guide

| Parameter | File | Default | When to change |
|---|---|---|---|
| `MIN_PLAYER_HEIGHT` | `basketball_demo.py` | 110 px | Camera closer → raise; farther → lower |
| `YOLO_CONF` | `basketball_demo.py` | 0.40 | More misses → lower; more FP → raise |
| `top_frac / bottom_frac` | `jersey_cropper.py` | 0.15 / 0.55 | Adjust if number crops miss the number |
| `lock_threshold` | `basketball_demo.py` | 3.0 | Lower for faster labels; higher for accuracy |
| `OCR_EVERY_N_FRAMES` | `basketball_demo.py` | 3 | Raise for speed; lower for accuracy |

---

## Expected accuracy

| Scenario | Detection | Jersey OCR |
|---|---|---|
| Clear sideline, good lighting | ~95% | ~80–90% |
| Partial occlusion | ~85% | ~60–75% |
| Player facing away | ~90% | ~40–60% (back number) |
| Motion blur (fast break) | ~80% | ~50–65% |

OCR accuracy improves significantly with multi-frame voting. A 15-second
clip at 30 fps = 450 frames; even reading every 3rd frame gives ~150
readings per player for voting.

---

## Origin

Adapted from [`autonomous-uav-vision-system`](https://github.com/devderev/autonomous-uav-vision-system).

Reused: YOLO detection architecture, video I/O loop, visualizer pattern.
Replaced: UAV-specific tracker → ByteTrack, added jersey OCR stack, roster matching, court zone filter.
