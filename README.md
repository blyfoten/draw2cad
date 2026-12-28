# draw2cad

Convert scanned, photographed, hand-drawn, and printed-to-PDF floor plans into clean, scaled, layered DXF/DWG **and** a portable, constraint-driven parametric CAD scene (`.d2c.json`).

> **Handing this repo to Claude / another developer?** Start with [CLAUDE.md](CLAUDE.md) for the complete architecture map, invariants, commands, and next-step roadmap, and [docs/parametric-redesign-plan.html](docs/parametric-redesign-plan.html) (also served at `http://127.0.0.1:8765/plan`) for the parametric CAD design spec and interactive demos.

Status: **working parametric converter** — **47/47 tests passing**, mean **F1 ≈ 0.74** at 50 mm on the 12-case synthetic benchmark (naive baseline `0.09`), sub-millisecond lexicographic linear constraint solving, and automatic witness-line dimension-chain binding on vector and raster plans.

## Highlights

- **Parametric Datum-Axis IR (`.d2c.json` v1):** Clusters walls onto shared face-aligned datum axes (`Axis`), models wall thicknesses as shared linear variables (`ThicknessClass`), preserves non-axial/curved walls via `FreeWall`, and supports metric & imperial units (`PROFILES["se" | "generic" | "imperial"]`).
- **3-Tier Lexicographic Linear Solver:** Solves exact hard dimensions (Tier 1), soft constraints strictly inside the Tier-1 nullspace (Tier 2), and image evidence strictly inside the Tier-1+2 nullspace (Tier 3) in `< 1 ms`, with exact SVD rank-based DOF status (`pinned` / `constrained` / `image_anchored` / `conflict`) and minimal conflicting-set detection.
- **Witness-Line Dimension Chains:** Automatically traces dimension lines, tick marks, and OCR values into face-to-face constraints, demoting redundant totals and noisy OCR conflicts to `reference` dimensions.
- **Direct Vector PDF + Phone-Photo Preprocessing:** Extracts vector strokes, pen weights, Bézier/polygonal door swings, and door frames (`karm`); auto-orients rotated sheets and dewarps perspective trapezoids on phone photos.
- **Explain-Away Residual Diff & Live Web Editor:** Visualises green (explained ink), red (unexplained drawing ink), and blue (phantom model), displays DOF-colored datum axes, lets you edit any dimension chain or wall thickness class live in the browser with instant re-solving and Undo, and exports both `.dxf` and `.d2c.json`.
- **AI Refinement Agent + Feedback Loop:** Supports Antigravity CLI (`gemini-4-neon-high` default), Claude Code, and Anthropic API backends over MCP tools, with structured developer-feedback logs (`python -m draw2cad.feedback --triage`).

## Setup

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"       # Linux / macOS
# .venv/Scripts/python -m pip install -e ".[dev]" # Windows
```

Optional: put `ANTHROPIC_API_KEY=...` in `.env` for optional AI sheet reading / API agent backend. Everything else runs locally (RapidOCR, OpenCV, PyMuPDF, SciPy, Shapely, ezdxf).

## Usage

```bash
.venv/bin/python -m draw2cad.web                                   # web app at http://127.0.0.1:8765
.venv/bin/python -m draw2cad.convert plan.pdf plan.dxf --no-ai     # command-line conversion
.venv/bin/python -m draw2cad.agent drawing.pdf out.dxf             # AI refinement agent
.venv/bin/python -m draw2cad.feedback --triage                     # summarize agent tool feedback
```

## Architecture (`draw2cad/`)

1. `raster.py` & `preprocess.py` — PDF/image ingest, auto-orientation, perspective dewarp, tone flattening, deskew, binarisation.
2. `vector_pdf.py` — Direct vector PDF extraction (walls, door arcs, windows, SHX pen filter).
3. `ocr.py` & `scale.py` — Local RapidOCR (horizontal + vertical), dimension lines/chains, scale bars, sheet-size notes, and room-area scale calibration.
4. `walls.py` & `openings.py` — Wall band extraction and door/window/sliding/garage opening detection with OCR module cross-checks.
5. `datum.py`, `datum_solver.py`, `dim_chains.py` — Portable `.d2c.json` v1 datum-axis IR, 3-tier lexicographic linear SVD solver + minimal conflict explainer + outer `log(k)` room-area calibration, and witness-line dimension-chain extractor/promoter.
6. `scene.py`, `solver.py`, `residual.py` — SceneGraph compatibility layer and explain-away pixel residual diff.
7. `convert.py`, `plan.py`, `dxf.py` — End-to-end pipeline, millimeter plan model, and layered DXF export.
8. `agent.py`, `mcp_server.py`, `agent_agy.py`, `agent_cc.py`, `feedback.py` — MCP tools, AI agent runners, and self-improvement feedback reporting.
9. `web/app.py` & `web/static/index.html` — Local FastAPI + SVG web app with live parametric dimension editing, DOF datum axes overlay, `.d2c.json` & `.dxf` export, and `/plan` architecture viewer.

## Tests & Benchmark

```bash
.venv/bin/python -m pytest -v                                      # 48 unit & integration tests
.venv/bin/python -m bench.synth --count 12 --seed 1                # generate synthetic cases into bench/cases
.venv/bin/python -m bench.run --converter draw2cad.convert:convert # score the converter
.venv/bin/python -m bench.run --converter bench.baselines:naive    # score naive baseline
```

| Metric | Meaning |
| --- | --- |
| `dW`, `dD` | Outer width/depth error, mm |
| `scX%`, `scY%` | Scale error per axis, fitted separately (positive = drawn too large) |
| `med`, `p95` | Distance from drawn wall faces to true faces, mm |
| `compl` / `prec` / `F1` | Share of true wall faces found / drawn faces that are real, within 50 mm |
| `doorR`, `winR` | Doors and windows found |
| `ext/int` | Wall faces on the right exterior/interior layer |

Reference points: `oracle` scores F1 ≈ `1.00`, `naive` scores F1 ≈ `0.09`, and `draw2cad.convert:convert` scores F1 ≈ `0.74`.
