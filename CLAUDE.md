# CLAUDE.md — Project Handoff & Architecture Guide for `draw2cad`

Welcome! This repository converts scanned, photographed, hand-drawn, and printed-to-PDF architectural floor plans into clean, scaled, layered DXF/DWG **and** a portable, constraint-driven parametric CAD scene (`.d2c.json` v1).

This document is the primary handoff brief for continuing development in Claude Code / Claude.

---

## 1. Core Engineering Principles (Read First)

1. **Stay 100% generic across drawings.** Never overfit heuristics, thresholds, or special cases to example PDFs. Every geometric tolerance must be expressed in mm (or derived from scale/noise), and every regional/unit convention (Swedish `9M`/`10/21`, metric, US imperial `12'-6 1/2"`) must stay isolated in locale profiles (`PROFILES` in `draw2cad/datum.py` and `draw2cad/standards/*.yaml`).
2. **Never silently fudge or clamp broken geometry.** If constraints conflict, report the minimal conflicting set (`ConflictSet`) instead of silently averaging contradictory dimensions. If a solved wall thickness violates plausible bounds, flag it in `thickness_violations` rather than clamping it. If two axes auto-merge, log the exact shift in `Axis.merge_shifts_mm`.
3. **Keep `.d2c.json` pure data.** `draw2cad/datum.py` defines the portable IR and `lift_from_plan()` / `compile_to_plan()` round-trip; solving lives in `draw2cad/datum_solver.py` and OCR/witness extraction lives in `draw2cad/dim_chains.py`. `SolveCache` is strictly derived and never the source of truth.
4. **Verify every geometry or solver change against both gates:**
   - Full unit + integration suite: `.venv/bin/python -m pytest -v` (currently **48/48 passing**).
   - 12-case synthetic benchmark gate: `.venv/bin/python -m bench.run --converter draw2cad.convert:convert` (currently **mean F1@50mm ≈ 0.74**).

---

## 2. Quickstart Commands

```bash
# Virtualenv (Linux; .venv/Scripts/python on Windows)
.venv/bin/python -m pytest -v                                   # Full test suite (48 tests)
.venv/bin/python -m draw2cad.web                                # Web app at http://127.0.0.1:8765
                                                                # Architecture plan at http://127.0.0.1:8765/plan
.venv/bin/python -m draw2cad.convert plan.pdf out.dxf --no-ai   # CLI conversion (offline)
.venv/bin/python -m draw2cad.agent plan.pdf out.dxf             # Run AI refinement agent
.venv/bin/python -m draw2cad.feedback --triage                  # Summarize agent tool-feedback reports
.venv/bin/python -m bench.synth --count 12 --seed 1             # Generate 12 synthetic benchmark plans
.venv/bin/python -m bench.run --converter draw2cad.convert:convert
```

---

## 3. Repository Map & Data Flow

### Ingestion & Geometry Extraction
- `draw2cad/raster.py` — Loads PDFs (PyMuPDF, preserving vector strokes + paper size) and raster images; paper-tone flattening, deskewing, binarisation, pen-width rendering.
- `draw2cad/preprocess.py` — Automatic 90°/180°/270° sheet orientation (`auto_orient`) and perspective trapezoid dewarping (`dewarp_sheet`) for phone photos.
- `draw2cad/vector_pdf.py` — Direct vector PDF extraction for walls (including angled walls), Bézier/polygonal door arcs, windows, and SHX pen filtering.
- `draw2cad/ocr.py` — RapidOCR text recognition (horizontal + rotated vertical pass) and numeric parsing.
- `draw2cad/scale.py` — Multi-cue scale inference: dimension lines + chains, scale bars/meter rulers, sheet-size/scale notes, outline refinement, room-area fallback, and thickness/door priors.
- `draw2cad/walls.py` — Extracts filled, outlined, hatched, and grey-filled walls into wall bands + exterior footprint.
- `draw2cad/openings.py` — Detects doors (swing arcs, hinges, adjacent doors, frames/`karm`), windows, sliding doors, and garage doors; cross-checks OCR module labels (`30/21`, `10/21`, etc.).
- `draw2cad/plan.py` & `draw2cad/dxf.py` — Immutable/compiled millimeter `Plan` (`Wall`, `Opening`, `Room`, `Text`, `DimChain`) and layered DXF export (`plan_to_dxf`) with door frames (`karm`) and interior-wall clipping.
- `draw2cad/convert.py` — End-to-end orchestrator (`prepare`, `analyze_prepared`, `sync_from_scene`, `build_datum_model`, `sync_from_datum`).

### Parametric CAD & Solvers (Key Focus Area)
There are currently **two** parametric representations while transitioning cleanly from the legacy scene graph to the new datum-axis architecture:

1. **New Datum-Axis Parametric IR (`.d2c.json` v1)** — co-designed with Claude Opus 5.5 (full spec + interactive SVG demos in `docs/parametric-redesign-plan.html`, served at `/plan`):
   - `draw2cad/datum.py` — Core pure-data IR:
     - `Axis` (`v` | `h` | `a` angled), `ThicknessClass` (shared `t_c` variable per wall family), `WallSpan` (hosted on an `Axis` with `ref="neg"|"center"|"pos"` face alignment and `WallEnd` topological termination), `FreeWall` fallback (preserves non-axial/curved walls with zero data loss), `DatumOpening` (wall-relative `side` & `hinge`), `ZoneDivider`, `DatumFixture`, first-class `RoomRecord`, `FaceRef`, `DatumConstraint` (`hard` | `soft` | `reference`), `SolveCache`, `PageTransform`, `Provenance`.
     - `PROFILES` (`"se"`, `"generic"`, `"imperial"`), `parse_length_mm()` (metric + imperial), `migrate()`, `lift_from_plan()`, `compile_to_plan()`.
     - Scale-aware axis clustering tolerance: `merge_tol_mm = min(25.0, max(12.0, 1.5 * mean_scale))` so intentional 30–70 mm steps are never silently merged.
   - `draw2cad/datum_solver.py` — **3-tier lexicographic linear SVD solver**:
     - Unified linear variable vector `(d_axes, t_classes)` so face-to-face wall thickness chains (`face_coord = axis.pos_mm + c * t_c`) stay 100% linear and solve in `< 1 ms`.
     - **Tier 1 (`hard`)** solved first; **Tier 2 (`soft`)** projected strictly into Tier-1 nullspace; **Tier 3 (image evidence `evidence_px`)** projected strictly into Tier-1+2 nullspace so noisy pixels can never corrupt exact dimensions or DOF counts.
     - Exact rank-revealing per-axis & per-class DOF classification (`pinned`, `constrained`, `image_anchored`, `conflict`).
     - `explain_conflicts()` — deletion-based minimal conflicting set finder.
     - `calibrate_scale_from_areas()` — outer robust `log(k)` scale calibration for dimensionless plans (with outlier rejection).
   - `draw2cad/dim_chains.py` — **Witness-line dimension-chain extractor & separate promoter**:
     - `extract_dim_chain_candidates()` (vector PDF first + raster fallback) matches OCR numbers against bracketing witness tick pairs so stray interior/furniture lines crossing a dimension line don't break chains.
     - `promote_candidates()` validates feasibility before promoting candidates to Tier 1; redundant overall totals and conflicting OCR readings are automatically demoted to `"reference"`.

2. **Legacy SceneGraph & Residual Diff** (still used by older scene edits and explain-away diff):
   - `draw2cad/scene.py` & `draw2cad/solver.py` — Earlier junction/wall graph + SciPy nonlinear least-squares solver (`Scene.from_result`, `solve`).
   - `draw2cad/residual.py` — Explain-away ink diff (`compute_residual`: green = explained ink, red = unexplained drawing ink, blue = phantom model) used by both the web UI and the AI agent.

> **Important sync invariant:** In `draw2cad/agent.py` (`run_tool`) and `draw2cad/web/app.py` (`edit_job`), edits in `DATUM_EDIT_OPS` (`move_axis`, `merge_axes`, `split_axis`, `add_dim_chain`, `add_divider`, `explain_conflict`) call `sync_from_datum(res)` directly and **must not** be followed by `recompute_rooms(res)` (which calls `sync_from_scene(res, run_solver=True)` and would overwrite datum-solved positions). Similarly, `undo_job` tags history entries as `"datum"` vs `"scene"` so undoing a datum edit restores via `sync_from_datum()`.

### AI Agent, MCP Server & Self-Improvement Loop
- `draw2cad/agent.py` — Agent tool definitions (`TOOLS`), `Session`, `run_tool`, `apply_edit`, `list_items`, `render_view`, `render_axes_view`, and `render_residual_image`.
  - Visual modes: `view_drawing(mode="overlay" | "original" | "residual" | "axes")`.
  - Datum tools in `edit_plan`: `move_axis`, `merge_axes`, `split_axis`, `add_dim_chain`, `add_divider`, `explain_conflict`.
  - Scene tools in `edit_plan`: `add_wall`, `modify_wall`, `move_wall`, `merge_walls`, `remove_walls`, `add_opening`, `modify_opening`, `remove_openings`, `add_fixture`, `remove_fixtures`, `add_constraint`, `rename_room`, etc.
- `draw2cad/mcp_server.py` — Exposes the agent tools over MCP (`stdio`).
- `draw2cad/agent_agy.py` — Antigravity CLI backend (`gemini-4-neon-high` default, `gemini-4-neon-xhigh`).
- `draw2cad/agent_cc.py` — Claude Code CLI backend.
- `draw2cad/feedback.py` — Captures per-run agent telemetry, before/after edit crops, and structured tool-shortcoming reports (`report_issue` + `finish(tool_feedback=...)`) into `feedback/<run>/dev_feedback.md` and rolled-up `feedback/REPORT.md` (viewable at `GET /api/feedback` or `python -m draw2cad.feedback --triage`).

### Web App (`draw2cad/web/`)
- `draw2cad/web/app.py` & `draw2cad/web/static/index.html` — FastAPI + vanilla SVG/JS viewer:
  - `POST /api/convert` — Converts upload, builds `Scene` + `DatumModel`, extracts witness dim chains.
  - `GET /api/jobs/{jid}/drawing.dxf` — Layered DXF download (all or visible layers).
  - `GET /api/jobs/{jid}/scene.d2c.json` — Portable `.d2c.json` v1 download.
  - `POST /api/jobs/{jid}/datum/edit` — Live editing of constraint values (supports metric + imperial text), priorities (`hard`/`soft`/`reference`), axis positions, and wall thickness classes, with full Undo (`POST /api/jobs/{jid}/undo`).
  - `GET /api/jobs/{jid}/residual.png` — Full-res explain-away residual diff.
  - `GET /plan` — Serves `docs/parametric-redesign-plan.html`.
  - Canvas features: layer toggles, **Show datum axes (DOF)** colored overlay, explain-away residual diff, 2-click scale calibration, interactive wall/opening/fixture/dim tools, and live **Parametric Datum & Constraints** sidebar.

---

## 4. Current Verified Baseline

- **Tests (`pytest`):** **48/48 passing** (`tests/test_agent_tools.py`, `tests/test_bench.py`, `tests/test_convert.py`, `tests/test_datum_model.py`, `tests/test_scene_solver.py`, `tests/test_vector_and_preprocess.py`).
- **Real CAD PDF (`535472.pdf`):** Lifts to `17` axes (`28` walls, `0` free walls, `7` thickness classes), automatically binds & promotes **16 witness dimension chains**, solves in `< 1 ms` (`19/24` constrained, `5` DOF, `0` conflicts, `0` thickness violations).
- **Synthetic Benchmark (`bench/`):** Mean F1@50mm `0.741` (baseline `naive` is `0.09`).

---

## 5. Recommended Next Steps for Claude

These are the highest-leverage next milestones, in priority order:

1. **Unify on `DatumModel` as the Single Source of Truth (Retire Dual-Graph Sync)**
   - Right now `convert.py` runs `Scene` + `solver.py` first and then lifts into `DatumModel`. Standard scene edits (`add_wall`, `add_opening`, `add_fixture`, etc.) mutate `res.scene` and re-lift `res.datum`, which can discard agent/user-added datum constraints if not merged carefully.
   - Next step: implement direct `DatumModel` mutation methods for walls, openings, fixtures, and rooms, port residual diff (`residual.py`) to read directly from `DatumModel`/`Plan`, and deprecate `scene.py` + `solver.py`.
2. **`.d2c.json` Import / Re-open Workflow**
   - Allow uploading or opening a saved `.d2c.json` directly in the web app (`POST /api/open-datum`) and CLI (`draw2cad.convert --from-datum scene.d2c.json out.dxf`) so parametric projects can be saved, versioned in git, reopened, edited, and re-exported without re-running OCR/CV.
3. **Interactive Canvas Datum Editing**
   - In `draw2cad/web/static/index.html`, make the rendered datum axes and dimension labels directly clickable/draggable on the SVG canvas (click a dim label to edit inline, click two wall faces to create a face-aligned `DatumConstraint`, inspect conflict highlights directly on the plan).
4. **Angled Wings, Curved Walls & Complex Multi-Wing Drawings**
   - `Axis(orientation="a", family_id=...)` and `FreeWall` are already in the IR and solver, but `lift_from_plan()` and `dim_chains.py` have primarily been battle-tested on rectilinear plans. Add synthetic & real test cases with 30°/45° wings, bay windows, and curved walls.
5. **Hardening Witness Dimension Extraction on Noisy Rasters & Imperial Plans**
   - Expand `dim_chains.py` raster fallback (arrowheads, oblique ticks, dot ticks, architectural stacked feet-and-inches) and add real-world regression tests across imperial, hand-drawn, and phone-photo floor plans.
6. **Agent Prompt Update for Datum-First Workflow**
   - Update the system prompt in `draw2cad/agent.py` to guide the refinement agent to inspect `view_drawing(mode="axes")` and fix missing/unconstrained walls via `add_dim_chain`, `merge_axes`, and `add_divider` before doing pixel-level tweaks.
