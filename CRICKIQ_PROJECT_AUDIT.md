# CrickIQ – Complete Project Audit, Gap Analysis & Enhancement Roadmap

**Audit Date:** 2026-12-25  
**Repository Root:** `c:\Users\Rohan\Documents\Cric analytics` (app nested inside `Cric-analytics/`)  
**Audit Scope:** Full-stack architecture, Computer Vision (MediaPipe), AI/ML (`CrickLM` vs proposed CNN/RNN/LSTM), Cricket Biomechanics, IoT (`ESP32`, `MPU6050`, `BNO085`), Security/Performance/QA, and Live Verification  
**Mode:** Read-only audit (no source files modified)

> **Executive Summary:** CrickIQ currently operates as a **single-image MediaPipe PoseLandmarker + deterministic rule-based coaching API** wrapped in a polished React UI. While MediaPipe 33-landmark detection genuinely works (`~0.09–0.10s` per image on CPU) and the Vite frontend compiles cleanly, **there is a substantial gap between the repository's documentation / Zeroth Review PPT scope and what is actually implemented**:
> - **AI/ML:** No CNN, RNN, or LSTM exists anywhere in the repo. `CrickLM` (`model.py`) is an untrained decoder-only transformer (`6.81M` actual unique parameters, not `10M`), `checkpoints/`, `data/`, and `logs/` are **empty**, no `train.py` exists, and `parse_generated_text()` **completely ignores** any generated transformer text.
> - **IoT:** Zero ESP32, MPU6050, or BNO085 firmware, protocol, ingestion endpoint, driver, or UI integration exists.
> - **Backend/Data:** Only **image** analysis (`POST /analyze`) and `GET /health` exist — no video pipeline, no database, no auth backend, no session history, no comparison endpoint, and no PDF export.
> - **Critical Verified Bugs:** An `atan2` wrap-around bug makes front-on `shoulder_alignment_angle_deg` evaluate to `147°–166°` instead of `14°–32°`, causing **2 of 3 real batting test photos** (Virat Kohli & MS Dhoni) to be **misclassified as bowlers**. Combined with an overwritten `player_type` field, `PlayerMismatchCard` then displays *"You selected bowler… appears to be a bowler"*.

---

## A. Project Overview

### Repository Structure & File Responsibilities

```text
Cric analytics/                         ← Git repository root
├── README.md                           ← Aspirational documentation (out of sync with code)
├── Pictures/                           ← Unreferenced screenshots (PIC 1.png, PIC 2.png)
└── Cric-analytics/                     ← Nested application directory
    ├── .vscode/
    │   ├── launch.json                 ← Chrome debug config for localhost:8080
    │   └── settings.json               ← Hardcoded C:\Python313\python.exe + extraPaths
    ├── Dhoni_test.jpg                  ← Real batting photo (660×555, side-on stance)
    ├── Dhoni test 2.jpg                ← Real batting photo (736×1308, lofted shot + wicketkeeper)
    ├── virat_test.jpg                  ← Real batting photo (1280×1821, front-on shot)
    ├── Backend/
    │   ├── main.py                     ← 418 lines: FastAPI app, MediaPipe extraction, OpenCV overlay, routes
    │   ├── requirements.txt            ← Python dependency pins (partially drifted from installed env)
    │   ├── pyrightconfig.json          ← extraPaths: ["cricklm"], pythonVersion: "3.13"
    │   ├── __pycache__/                ← Tracked in git (should be ignored)
    │   └── cricklm/
    │       ├── __init__.py             ← Empty (0 bytes)
    │       ├── model.py                ← 299 lines: GPT-style Causal Transformer (CrickLM, unused at runtime)
    │       ├── tokenizer.py            ← 148 lines: Regex word-level tokenizer (CrickTokenizer)
    │       ├── dataset.py              ← 235 lines: 8.6 KB hardcoded synthetic corpus + DataLoader
    │       ├── inference.py            ← 640 lines: Heuristic player detector + rule-based analyzer
    │       ├── pose_landmarker_full.task ← 9.4 MB MediaPipe model (tracked in git)
    │       ├── checkpoints/            ← EMPTY
    │       ├── data/                   ← EMPTY
    │       ├── logs/                   ← EMPTY
    │       └── __pycache__/            ← Tracked in git (should be ignored)
    └── Frontend/
        ├── package.json                ← React 18.3.1, Vite 5.3.4 (NO Tailwind/Framer/GSAP/TS/Router)
        ├── vite.config.js              ← Dev server on port 8080
        ├── index.html                  ← Title: "CricIQ" (inconsistent with "CrickIQ")
        ├── .gitignore                  ← Ignores dist/ & node_modules/, yet dist/ is tracked in git
        ├── dist/                       ← Tracked build output in git
        └── src/
            ├── main.tsx                ← 9 lines: React root mount
            └── App.tsx                 ← 2,032 lines: Monolithic SPA (inline CSS + all pages/views)
```

### Actual vs. Documented Tech Stack

| Layer | Claimed in `README.md` / Zeroth Review | Actually Implemented (Verified) |
|---|---|---|
| **Frontend** | React, TypeScript, TailwindCSS, Framer Motion, GSAP, Lenis, Shadcn UI | React `18.3.1` + Vite `5.4.21` + inline CSS strings (`App.tsx`). No `tsconfig.json`, no `typescript` pkg, no Tailwind, no Framer/GSAP/Lenis/Shadcn. |
| **Backend** | FastAPI, Python, OpenCV, MediaPipe, NumPy, Pydantic | FastAPI `0.115.0`, Uvicorn `0.30.5`, Starlette `1.7.0` (monkeypatched in `main.py`), OpenCV (`4.13.0.92` headless + `4.12.0.88` full both installed), MediaPipe `0.10.33`, Pillow `11.3.0`, NumPy `2.2.6`, PyTorch `2.12.1`. |
| **AI/ML** | CNN + LSTM + RNN baseline; custom-trained `CrickLM-10M` | Untrained `CrickLM` (`6.81M` unique params). Runtime runs 100% rule-based `if/elif` logic in `cricklm/inference.py`. Zero CNN/RNN/LSTM. |
| **IoT** | ESP32, MPU6050, BNO085 | **None.** No firmware, serial/BLE/MQTT/WebSocket code, or packages (`pyserial`, `bleak`, `paho-mqtt` not installed). |
| **Database** | SQLite (dev), Firebase (prod) | **None.** No DB schema, ORM usage, SQLite file, or Firebase SDK. |
| **API Routes** | `/analyze/image`, `/analyze/video`, `/compare`, `/report/{id}`, `/history` | Only `GET /health` and `POST /analyze` (plus FastAPI auto-docs `/docs`, `/redoc`, `/openapi.json`). |
| **Deployment** | Vercel (frontend), Render (backend) | No `vercel.json`, `render.yaml`, `Dockerfile`, or CI/CD workflows. |

### Actual End-to-End Request Flow

```text
Frontend (App.tsx:1037 handleFile)
  → POST http://localhost:8000/analyze (multipart/form-data: file, player_type)
  → Backend/main.py:358 analyze()
      1. Content-type prefix check ("image/") + 15 MB size limit
      2. PIL.Image.open() → RGB→BGR → resize_image(max_dim=1080)
      3. extract_pose(): MediaPipe PoseLandmarker (IMAGE mode, num_poses=1)
         → Detects 33 raw landmarks; retains 13; computes 8 joint angles & 7 body metrics
      4. draw_skeleton(): Darkens image, draws 14 bone lines, 13 joints, 4 angle pills
         → JPEG encode (quality=88) → base64 data URI
      5. run_crick_analysis() → CrickLMInference.analyze()
         → detect_player_type() heuristic score
         → Auto-switches actual_type if mismatch & confidence >= 0.62
         → build_analysis_prompt() → _generate_text() returns "" (no checkpoint)
         → parse_generated_text() IGNORES text, runs rule-based if/elif checks
      6. JSONResponse: { success, elapsed_seconds, annotated_image, features, analysis }
  → Frontend renders either PlayerMismatchCard or ResultPanel (4 tabs)
```

---

## B. Completed Features (Genuinely Implemented & Verified)

| Feature | Evidence / Location | Verification Result |
|---|---|---|
| Single-image upload UI (drag-and-drop + click) | `App.tsx:598-642` (`UploadZone`) | Verified in source & Vite build |
| Image pose detection via MediaPipe Tasks API (33 raw landmarks) | `main.py:88-110, 149-170`, `pose_landmarker_full.task` (9.4 MB) | Verified: detects pose in `0.09–0.10s` on all 3 test images; rejects blank image cleanly |
| 2D joint-angle calculation (8 joints: L/R elbow, knee, shoulder, hip) | `main.py:73-82, 124-132, 199-207` | Verified with visibility filtering `< 0.3` for angles only |
| Skeleton overlay image generation (base64 JPEG) | `main.py:260-338` (`draw_skeleton`) | Verified: draws bones, joints, 4 angle pills, watermark |
| Rule-based batsman & bowler feedback generation | `inference.py:145-549` (`parse_generated_text`) | Verified: returns structured JSON (summary, scores, weaknesses, zones, drills, strengths, pro string) |
| Health check endpoint (`GET /health`) | `main.py:347-354` | Verified: reports `status`, `service`, `model`, `mediapipe_model: True` |
| Image analysis endpoint (`POST /analyze`) | `main.py:357-417` | Registered and runnable (with Starlette monkeypatch workaround) |
| Results display UI (score rings, skeleton image, 4 tabs) | `App.tsx:757-1005` (`ResultPanel`) | Displays live backend response fields (not hardcoded sample results) |
| Landing page visual design & browser history navigation | `App.tsx:203-573, 1933-2031` | Builds cleanly with Vite (`202.75 kB` JS, `60.33 kB` gzip) |
| Untrained CrickLM PyTorch transformer code module | `cricklm/model.py`, `cricklm/tokenizer.py` | Instantiates cleanly (`6,813,696` unique params); not used during inference |

---

## C. Incomplete Features (Partially Implemented)

| Feature | What Exists | What Remains |
|---|---|---|
| **Player Type Auto-Detection & Mismatch Handling** | Heuristic scoring in `inference.py:32-106` and `PlayerMismatchCard` in `App.tsx:648-755` | Fix `atan2` bug, camera-angle/handedness bias, and `App.tsx:1233` reading overwritten `player_type` instead of `original_selection` |
| **CrickLM Transformer Pipeline** | Model (`model.py`), tokenizer (`tokenizer.py`), synthetic corpus (`dataset.py`), load/generate wrapper (`inference.py:553-608`) | Missing `train.py`, real corpus, trained checkpoint, tokenizer artifact, evaluation script, and actual integration of generated output inside `parse_generated_text()` |
| **MediaPipe Landmark Utilization** | MediaPipe returns 33 2D + 3D world landmarks | Backend keeps only 13 2D landmarks (`main.py:241-249`), discarding eyes, ears, hands/fingers, heels, foot indices, and 3D `pose_world_landmarks` |
| **Skeleton Angle Annotations** | Labels `right_elbow`, `left_elbow`, `right_knee`, `left_knee` (`main.py:307-310`) | Shoulders & hips computed but never drawn; low-visibility joints still drawn; labels lack image-boundary clamping |
| **Authentication UI** | Visually complete `LoginPage` & `SignUpPage` (`App.tsx:1255-1768`) | Uses `setTimeout(..., 1200)` fake auth; no backend auth API, token handling, user session, password reset, or route guard |
| **Professional Player Comparison** | Hardcoded score-bucket string (`pro_map` in `inference.py:399-405, 527-531`) | No reference player landmark/angle database, no Euclidean/cosine similarity computation, no visual overlay |
| **Error Handling** | Basic HTTP 400/422/500 responses and frontend banner | Missing `None` content-type guard, `player_type` validation, EXIF orientation handling, non-JSON error handling in `App.tsx`, and broken fallback path |
| **Bowling Biomechanics Rules** | Checks only `right_shoulder`, `right_knee`, `shoulder_alignment_angle_deg` (`inference.py:409-531`) | Ignores `left_knee`, `left_shoulder`, elbows (ICC legality check), hips, trunk flexion, lateral tilt, and wrist position |

---

## D. Missing Features (Proposed Scope — Not Implemented)

1. **Video Processing Pipeline:** No video upload (`.mp4`/`.mov`), OpenCV `VideoCapture` frame extraction, temporal tracking (`RunningMode.VIDEO`), key-event detection (release frame, impact frame, back/front-foot contact), or slow-motion playback.
2. **CNN, LSTM, and RNN Models:** Zero architecture code, weights, training scripts, datasets, or evaluation metrics for CNN per-frame feature extraction, LSTM sequence modeling, or RNN baseline.
3. **Batting Shot & Bowling Action Classification:** No multi-class classifier (e.g., cover drive, pull, cut, sweep; fast, spin, off-spin, leg-spin, seam/swing).
4. **IoT Hardware Integration:** Zero ESP32 firmware, MPU6050/BNO085 driver code, sensor calibration, BLE/Wi-Fi/MQTT/WebSocket streaming, timestamp sync with video, or sensor fusion.
5. **Database & Persistence:** No SQLite/PostgreSQL/Firebase setup, no user/player/session/report models, no analysis history storage.
6. **Dashboard & Player Profiles:** No authenticated dashboard, separate batting/bowling dashboards, player handedness/age/role profile, or multi-session progress charts.
7. **Side-by-Side Comparison & Reference Benchmarking:** No dual-player or player-vs-pro visual/metric comparison.
8. **PDF Report Generation:** No client-side or server-side report export.
9. **Automated Test Suite & CI/CD:** Zero unit tests, API integration tests, frontend tests, or deployment configs.
10. **Separate `train.py` & Evaluation Suite:** Referenced in `inference.py:581` (`python train.py`), does not exist.

---

## E. Bugs and Issues (Verified)

### Critical

| # | Location | Bug / Issue | Verified Evidence |
|---|---|---|---|
| C1 | `Backend/main.py:223-228` | **`atan2` wrap-around bug on shoulder & hip alignment angles.** `atan2(rs.y - ls.y, rs.x - ls.x)` produces `~180°` whenever the person faces the camera (`rs.x < ls.x`). | Verified on all 3 test images: `virat_test.jpg` → `152.4°` (actual tilt `27.6°`), `Dhoni_test.jpg` → `166.2°` (actual `13.8°`), `Dhoni test 2.jpg` → `147.8°` (actual `32.2°`). Forces `+2` to `bowl_score` on every front-on batsman and prevents `abs(sa) < 15` from ever triggering for front-on bowlers! |
| C2 | `Backend/cricklm/inference.py:32-106, 617-618` | **Systematic player-type misclassification.** Combined with C1, `wrist_height_normalized` (crop-dependent!) and `stance_to_shoulder_ratio` (viewpoint-dependent!) falsely override user selection. | Verified: **`virat_test.jpg` (Virat Kohli batting)** misclassified as **`bowler` (64%)**; **`Dhoni test 2.jpg` (MS Dhoni batting)** misclassified as **`bowler` (71%)**. |
| C3 | `Backend/cricklm/inference.py:578-582, 548` & `main.py:352` | **False model attribution & dead transformer output.** `parse_generated_text(text, ...)` never reads `text`. Even with no checkpoint loaded (`_loaded=False`), API returns `"model": "CrickLM-10M (local transformer)"`. | Verified: `CrickLMInference._loaded == False`, yet all 3 analyses returned `model='CrickLM-10M (local transformer)'`. |
| C4 | `Frontend/src/App.tsx:1233` & `inference.py:540, 618` | **Broken mismatch card label.** Backend overwrites `result.player_type` with `detected_type` when `is_mismatch=True`. Frontend passes `requestedType={analysis.player_type}` instead of `analysis.original_selection`. | Verified: `virat_test.jpg` sent as `batsman` returned `player_type='bowler'`, causing UI to print *"You selected bowler analysis, but this image appears to be a bowler (64% confidence)."* |
| C5 | `Backend/main.py:192` | **Heuristic fallback crashes unconditionally.** `offsets.get(idx(0,0))` attempts to call integer `idx` as a function. | Verified in audit script: raises `TypeError: 'int' object is not callable`. |
| C6 | `Backend/cricklm/dataset.py:187-218` | **Severe train/validation data leakage (98.6%).** Stride-1 sliding windows followed by `random_split` leaks 127/128 identical tokens between train and val sets. | Verified: `138/140 (98.6%)` of val samples are ±1 token shifted copies of train samples; max overlap = `127/128` tokens. |

### Major

| # | Location | Bug / Issue | Verified Evidence |
|---|---|---|---|
| M1 | `Backend/main.py:14-23, 39` | **Fragile Starlette 1.0+ monkeypatch.** Environment pairs `fastapi 0.115.0` with `starlette 1.7.0`, requiring runtime patching of `Router.__init__` and `FastAPI.max_body_size`. | Verified: installed `fastapi==0.115.0`, `starlette==1.7.0`, `uvicorn==0.30.5`. Also triggers deprecation warnings (`HTTP_422_UNPROCESSABLE_ENTITY`). |
| M2 | `Backend/main.py:365` | **Crash when `file.content_type` is `None`.** `file.content_type.startswith("image/")` throws unhandled `AttributeError` (HTTP 500). | Verified: raises `AttributeError: 'NoneType' object has no attribute 'startswith'`. |
| M3 | `Backend/main.py:210-238` | **No visibility filtering on body metrics & no normalization.** `stance_w`, `head_off`, `wrist_h`, `shoulder_angle`, `hip_angle` ignore landmark visibility; `head_off` is raw pixels; `wrist_h` is image-frame height (crop-dependent). | Verified: `Dhoni_test.jpg` has 7 landmarks with `vis < 0.5` (including `right_ankle` #28); `Dhoni test 2.jpg` has `right_ankle` `vis < 0.5`; `head_off` is `-110px` to `-131px` on all 3 images. |
| M4 | `Backend/main.py:374` | **No EXIF orientation fix (`ImageOps.exif_transpose`).** Smartphone portrait photos with EXIF rotation flags will be processed rotated 90°/180°/270°. | Verified by code inspection. |
| M5 | `Backend/main.py:358-402` | **Blocking CPU inference inside `async def` route.** MediaPipe + OpenCV + PyTorch run synchronously on the event loop thread, stalling concurrent requests. | Verified by code inspection. |
| M6 | `Backend/main.py:360` & `inference.py:409` | **Unvalidated `player_type` form parameter.** Any invalid value (e.g. `"keeper"` or typo) silently enters the `else:` bowler branch. | Verified by code inspection. |
| M7 | `Frontend/src/App.tsx:289` | **Fabricated landing-page metrics.** Hero displays `"98% Accuracy"`, `"2.4s Analysis"`, `"10M Parameters"` with zero evaluation backing (`6.81M` actual params, no trained model, no accuracy dataset). | Verified against `model.py` (`6,813,696` params) & empty `checkpoints/`/`data/`. |
| M8 | `Backend/cricklm/inference.py:418` | **Unsubstantiated medical injury-risk claim.** Bowler rule states *"increases injury risk to shoulder"* from a single 2D photo without clinical basis. | Verified in source. |
| M9 | `Frontend/src/App.tsx:1052-1054` | **Unchecked `res.json()` before `res.ok`.** Non-JSON 500/proxy errors throw JSON parse error masking real error message. | Verified in source. |
| M10 | `Frontend/src/App.tsx:332, 381` | **React Rules of Hooks violation.** `useFadeUp()` is called inside `.map()` callbacks in `Pipeline` and `Features`. | Verified in source. |
| M11 | `Frontend/src/App.tsx:1269, 1533` | **Fake authentication.** Login and signup simulate success via `setTimeout(..., 1200)` with no validation against a backend; `/product` is directly accessible with no auth check. | Verified in source. |
| M12 | `Backend/requirements.txt` & Python env | **Dependency drift & dual OpenCV install.** Both `opencv-python-headless 4.13.0.92` and `opencv-python 4.12.0.88` are installed; `numpy` (`2.2.6` vs `2.4.4`), `pillow` (`11.3.0` vs `12.1.1`), `tqdm` (`4.67.1` vs `4.68.3`) drift from pins. | Verified via `importlib.metadata`. |

### Moderate & Minor

| # | Location | Issue |
|---|---|---|
| O1 | `Frontend/src/App.tsx:1045` | `URL.createObjectURL(file)` never revoked via `URL.revokeObjectURL` (memory leak on repeated uploads). |
| O2 | `Frontend/src/App.tsx:1154, 211, 559` | Poor mobile responsiveness: hardcoded `gridTemplateColumns: "1fr 1fr"`, `80px`/`48px` padding, and `position: absolute` footer nav bar causing overlaps. |
| O3 | `Frontend/package.json` | No `typescript` or `tsconfig.json` — Vite strips types without type-checking (`App.tsx` uses `.tsx` extension unchecked). |
| O4 | `Frontend/src/App.tsx:560, 1416` | Dead links: `"Docs"`, `"Privacy"`, `"Forgot password?"` all point to `href="#"`. |
| O5 | `Backend/main.py:42-44` | Overly permissive CORS: `allow_origins=["*"]`, `allow_methods=["*"]`, `allow_headers=["*"]`. |
| O6 | `Backend/main.py:364-377` | File validation trusts client `Content-Type` header instead of magic bytes / allowed formats (`PIL.Image.format`) and lacks decompression-bomb / dimension guard. |
| O7 | `Backend/main.py:102` | `num_poses=1` on multi-person frames (`Dhoni test 2.jpg` includes wicketkeeper) has no largest-person / foreground selection logic. |
| O8 | `Backend/cricklm/model.py:38-47, 296` | `num_params()` reports `8,853,504` vs actual `6,813,696` (double-counts weight-tied `lm_head`, misses FFN bias & `ln_final`); line 296 hardcodes `3` instead of importing `EOS_ID`. |
| O9 | `Backend/cricklm/inference.py:1-2, 18-28, 150, 152` | Dead code / unused imports: `json`, `math`, `angle_severity()`, `lk` (left knee), `le` (left elbow) computed/assigned and never used. |
| O10 | `Backend/main.py:318-331` | Skeleton pill labels can render clipped off-screen when joints are near the right/top edge. |
| O11 | `Backend/main.py:293-305` | Skeleton draws bones/joints even for low-visibility landmarks (`vis < 0.3`). |
| O12 | `Backend/main.py:14` & `Frontend/src/App.tsx:13` | Hardcoded `API_URL = "http://localhost:8000"` instead of `import.meta.env.VITE_API_URL`. |
| O13 | `Frontend/src/App.tsx` | Single 2,032-line file mixes CSS, SVG icons, landing page, auth, analysis studio, and custom scrollbar. |
| O14 | `Frontend/src/App.tsx:1836, 1862` | `CustomScrollbar` mutates `(dragLoop as any)._prevY` and has no touch event support. |
| O15 | `Frontend/src/App.tsx:1139-1140` | Error hint suggests `uvicorn main:app --port 8000` (fails if `uvicorn` not on PATH; safer: `python -m uvicorn`). |
| O16 | Git tracking | No root `.gitignore`. `__pycache__/*.pyc`, `Frontend/dist/`, and `pose_landmarker_full.task` (9.4 MB) are committed to git. |
| O17 | `Frontend/index.html:6` & repo nesting | Title says `CricIQ` instead of `CrickIQ`; nested `Cric analytics/Cric-analytics/` directory layout; unreferenced `Pictures/` files. |
| O18 | `README.md` | Documents nonexistent endpoints, unused frontend libraries, unimplemented DB, video pipeline, PDF export, and comparison mode. |
| O19 | MediaPipe cleanup | On Python shutdown, `PoseLandmarker.__del__` emits `TypeError: 'NoneType' object is not callable` (non-fatal teardown warning; explicit `close()` in FastAPI lifespan handler recommended). |

---

## F. AI/ML Gap Analysis

### Checklist Against Proposed Architecture (Zeroth Review PPT)

| Question | Verified Answer |
|---|---|
| 1. Are actual trained models implemented? | **No.** Zero `.pt`/`.pth`/`.onnx`/`.h5` checkpoints exist (`checkpoints/` is empty). |
| 2. Trained vs. pretrained models? | Only Google's pretrained `pose_landmarker_full.task` is present. `CrickLM` is untrained. |
| 3. Are CNN, RNN, and LSTM genuinely implemented? | **No.** Zero occurrences of `Conv1d`/`Conv2d`, `LSTM`, or `RNN` exist anywhere in the codebase. Only a GPT-style causal Transformer (`CrickLM`) exists. |
| 4. Are MediaPipe landmarks passed to ML models? | **No.** `inference.py` passes a text prompt string into an unloaded transformer and discards its output; actual analysis uses Python `if/elif` rules. |
| 5. Is temporal information preserved? | **No.** Single-frame static images only; no sequence tensors `(T, 33, 3)` or sliding video windows. |
| 6. Are batting and bowling models separated? | Only as `if player_type == "batsman": ... else: ...` rule branches (`inference.py:166, 409`). |
| 7. Are predictions based on meaningful features? | Partially — knee/elbow/shoulder angles are meaningful, but raw-pixel `head_off`, crop-relative `wrist_h`, broken `atan2` shoulder angle, and missing handedness make current outputs unreliable. |
| 8. Is there a training & testing pipeline? | **No.** `train.py` does not exist. |
| 9. Are datasets available and structured? | **No.** `data/` is empty. `dataset.py` contains only a hardcoded `8,592`-char (`1,529`-token, `565`-word) synthetic prose string (`SYNTHETIC_CORPUS`). |
| 10. Are accuracy, precision, recall, F1, confusion matrix implemented? | **No.** Zero evaluation code or metrics exist. |
| 11. Possibility of data leakage? | **Confirmed YES.** `dataset.py:187-218` has **98.6% adjacent-window leakage** (127/128 shared tokens between train and val). |
| 12. Are predictions reproducible and reliable? | Rule-based path is deterministic given identical pixels, but unreliable due to bugs C1/C2/M3 and zero statistical validation. (Transformer `generate()` uses stochastic sampling with no seed.) |

### Architectural Critique
- **Why a from-scratch 6.81M-param LM is the wrong tool for the core CV task:** A decoder-only language model trained on 1,529 tokens of generic cricket prose cannot reliably classify shots, deliveries, or biomechanical flaws from numeric angles — and generating free-text coaching advice only to parse it back into JSON adds failure modes without accuracy gains.
- **Recommended AI/ML Architecture (aligned with PPT):**
  1. **Pose Sequence Input:** Extract normalized 3D `pose_world_landmarks` (`33 × 4 = 132` features: `x, y, z, visibility`) + engineered joint angles/velocities per frame → tensor `(B, T, F)`.
  2. **Model Family (trainable on modest labelled video datasets):**
     - **Baseline:** Vanilla `RNN` / `GRU` sequence classifier.
     - **Temporal Core:** `BiLSTM` or `1D-CNN + LSTM` hybrid (1D-CNN extracts local spatial/kinematic motifs per frame window; LSTM captures phase transitions: stance → stride → impact/release → follow-through).
     - **Spatial CNN (optional):** Fine-tuned lightweight 2D CNN (e.g., MobileNetV3 / ResNet18) only if raw RGB cues (bat angle, ball, crease) are added on top of pose landmarks — do **not** run heavy 2D CNNs redundantly just to re-learn skeleton geometry.
  3. **Coaching Explanation Layer:** Keep biomechanical defect detection **deterministic/classifier-driven**, then use templates or a genuinely fine-tuned/prompted LLM strictly for natural-language phrasing (clearly labelled as rule-based when no model weights are loaded).

---

## G. Computer Vision & Cricket Biomechanics Gap Analysis

### MediaPipe & CV Pipeline Audit

| Capability | Status | Finding / Required Improvement |
|---|---|---|
| Image pose detection | ✅ Working | MediaPipe `PoseLandmarker` (`IMAGE` mode), `0.09–0.10s`/image on CPU |
| Video pose detection | ❌ Missing | Needs `cv2.VideoCapture` + `RunningMode.VIDEO` (`detect_for_video` with monotonically increasing timestamps) |
| Landmark count & 3D | ⚠️ Partial | Only 13 of 33 2D landmarks stored; `pose_world_landmarks` (metric 3D, camera-distance invariant!) completely discarded |
| Visibility filtering | ⚠️ Partial | Checked `< 0.3` for angles only; ignored for body metrics and skeleton rendering. Recommend `< 0.5` gating + per-metric confidence flags |
| `shoulder_alignment_angle_deg` | 🐛 Broken | `atan2` wrap-around returns `147°–166°` instead of `14°–32°` |
| `hip_alignment_angle_deg` | 🐛 Broken | Same `atan2` wrap-around bug (`158°–171°` on test images) |
| `head_offset_from_center_px` | ⚠️ Flawed | Raw pixels vary by image resolution & side-on stance; must normalize by torso/shoulder length and account for camera angle |
| `wrist_height_normalized` | ⚠️ Flawed | `1 - y/image_h` depends on photo crop! Must normalize relative to body bounds (ankle-to-nose or hip-to-shoulder height) |
| Handedness / camera angle | ❌ Missing | Hardcodes `right_knee` / `right_elbow` / `right_shoulder` regardless of left/right-handed player or front-on vs side-on view |
| Multi-person handling | ⚠️ Missing | `num_poses=1` can lock onto wicketkeeper/umpire/crowd (`Dhoni test 2.jpg` has a wicketkeeper in background); increase `num_poses` and select largest/centered bounding box |
| Lighting / blur / EXIF | ⚠️ Missing | No EXIF transpose, blur/exposure warning, or low-light enhancement |
| Skeleton overlay | ⚠️ Partial | Draws only 4 angle labels, unclipped text pills, no visibility-based color coding, no biomechanical reference arcs |

### Cricket Biomechanics Coverage Matrix

#### Batting Metrics

| Metric | Implemented? | Scientifically Meaningful? | Needs Extra Landmarks / Video / IoT? |
|---|---|---|---|
| Stance width ratio | ⚠️ Partial | Weak in side-on views (horizontal foreshortening) | Needs 3D `world_landmarks` + camera-angle awareness + foot indices (`29–32`) |
| Balance (center-of-mass vs base) | ❌ Heuristic only | No — currently only checks `abs(head_off) > 25px` | Needs 3D hips/shoulders/ankles/heels (`29, 30`) + toes (`31, 32`) |
| Head position & stability | ⚠️ Static pixel offset | Offset in pixels is unreliable; **stability** cannot be measured from 1 image | Needs torso-normalized head offset (image) + video frame-to-frame head drift (temporal) |
| Shoulder alignment | 🐛 Broken | `atan2` returns `~150°–166°` front-on | Fix formula (`dx` abs or folded to `[-90°, 90°]`); add 3D yaw via `z` coords |
| Front-leg / back-leg positioning | ❌ Missing | Hardcodes `right_knee` only; ignores `left_knee` and handedness | Needs `handedness` input + both knees/ankles/feet |
| Knee flexion | ⚠️ Partial | Single 2D knee angle (`right_knee` only) is viewpoint-dependent | Use 3D `world_landmarks` for both knees across stance/stride/impact |
| Hip & torso rotation (X-factor) | ❌ Missing | Only broken 2D `hip_alignment_angle_deg` | Needs 3D shoulder-vector vs hip-vector yaw angle across video frames + **BNO085** trunk IMU |
| Elbow positioning | ⚠️ Partial | `right_elbow` only; ignores lead vs bottom hand & `left_elbow` | Needs handedness + both elbows + shot phase (backlift vs impact) |
| Wrist positioning / grip | ⚠️ Partial | Only crop-relative `wrist_h` | Needs body-relative height, hand landmarks (`17–22`), and **MPU6050/BNO085** on bat handle/wrist for cocking & whip |
| Weight transfer | ❌ Missing | Impossible from 1 static image | Needs video frames (stance → stride → impact) + foot contact timing |
| Follow-through | ❌ Missing | Impossible from 1 static image | Needs full shot video sequence (LSTM/BiLSTM) |
| Shot consistency / bat speed | ❌ Missing | Not measured | Video consistency across shots + **MPU6050/BNO085** IMU mounted on bat handle for angular velocity & bat-head speed |

#### Bowling Metrics

| Metric | Implemented? | Scientifically Meaningful? | Needs Extra Landmarks / Video / IoT? |
|---|---|---|---|
| Run-up & approach | ❌ Missing | Not measured | Needs video tracking (velocity, deceleration, straightness) |
| Back-foot contact (BFC) | ❌ Missing | Not measured | Needs video phase detection + foot landmarks (`29–32`) |
| Front-foot contact (FFC) | ❌ Missing | Not measured | Needs video phase detection + **ankle/shin IMU impact peak** (MPU6050) |
| Bowling arm rotation | ❌ Missing | Not measured | Needs high-FPS video (≥120 fps recommended) or **BNO085** wrist/forearm IMU |
| Shoulder alignment (side-on/front-on) | 🐛 Broken | `atan2` wrap-around invalidates `< 15°` check | Fix angle formula + compute 3D shoulder-vs-crease orientation |
| Elbow extension (ICC 15° rule) | ❌ Missing | Not checked at all (note: `Features` card falsely claims "illegal action flags"!) | Needs high-FPS multi-frame 3D angle from upper-arm horizontal to release + **IMU** for high-precision validation; **do NOT claim ICC compliance from 1 photo** |
| Trunk flexion & lateral bending | ❌ Missing | Not measured | Needs 3D hip-midpoint → shoulder-midpoint vector angle vs vertical |
| Front-leg bracing | ⚠️ Partial | Checks `right_knee < 150°` at an unknown phase (not FFC→release) and assumes right-arm bowler's front knee is `right_knee` (for a **right-arm** bowler, the front knee is actually the **LEFT knee**!) | **Fix left/right mapping** + measure knee angle change from FFC to ball release in video |
| Wrist position at release | ❌ Missing | Not measured | Needs hand landmarks (`17–22`) + release-frame detection + **IMU** |
| Release-point height & consistency | ⚠️ Proxy only | `right_shoulder < 135°` is a crude proxy, not wrist release height or frame consistency | Needs release-frame detection + normalized wrist height + multi-ball variance |
| Follow-through | ❌ Missing | Not measured | Needs post-release video sequence |

> **Important Scientific & Medical Disclaimer Rule:** Pose estimation from monocular 2D/3D video cannot diagnose medical injuries. Remove phrasing like *"increases injury risk to shoulder"* (`inference.py:418`) and replace with measurable biomechanical observations (e.g., *"elbow/arm path falls below shoulder plane; reduced release height observed"*). Flag excessive lateral trunk bend or knee collapse strictly as **coaching/load-monitoring indicators**, recommending qualified coaching/physio review.

---

## H. IoT Integration Gap Analysis

**Current Status: 0% implemented.** No references to `ESP32`, `MPU6050`, `BNO085`, `I2C`, `BLE`, `MQTT`, `WebSocket`, or `IMU` exist anywhere in code or `requirements.txt`.

### Recommended Practical Architecture (Phase 4)

```text
┌─────────────────────────────────────┐
│ Wearable / Bat-Mounted Hardware     │
│  • Bat Handle / Wrist: BNO085       │  (9-DoF fused quaternion + low drift)
│  • Forearm / Lower Back: MPU6050    │  (6-DoF accel + gyro, raw kinematics)
│  • MCU: ESP32 (I2C, 100–200 Hz)     │
└─────────────────┬───────────────────┘
                  │  Wi-Fi WebSocket (JSON/binary packets, 50–100 Hz stream)
                  │  [Fallback: BLE GATT or local SD/CSV batch upload]
                  ▼
┌─────────────────────────────────────┐
│ FastAPI Backend (/ws/iot & /iot/*)  │
│  • Ring buffer + NTP/epoch sync     │
│  • Bias calibration & complementary │
│    / Madgwick filter (MPU6050)      │
│  • Event triggers (impact/release   │
│    accel spike → aligns video t=0)  │
│  • Sensor + pose time-series store  │
└─────────────────┬───────────────────┘
                  │  Fused timeline (Video Frames + IMU)
                  ▼
┌─────────────────────────────────────┐
│ React Dashboard (Recharts / Canvas) │
│  • Live accel/gyro/orientation plot │
│  • Synchronized video + IMU cursor  │
│  • Bat swing speed / arm omega      │
└─────────────────────────────────────┘
```

| Requirement | Implementation Notes |
|---|---|
| **Sensor Communication** | ESP32 connects via I2C (`SDA=21, SCL=22`), MPU6050 (`0x68`), BNO085 (`0x4A` or SPI/UART-RVC for higher stability). |
| **Calibration** | Static zero-offset bias calibration on startup (2–3s stationary) stored in ESP32 NVS; BNO085 on-chip calibration status flag sent per packet. |
| **Sampling Rate** | `100–200 Hz` for bowling arm/bat swing peaks (`±16g` accel, `±2000°/s` gyro — default `±250°/s` saturates immediately during a swing/bowl!). |
| **Video–Sensor Sync** | Hardware clap/tap sync spike (accel peak aligns with audio/visual bat-tap frame) or shared epoch ms timestamp when triggered via UI. |
| **Data Schema** | `{ device_id, sensor_type, seq, ts_ms, ax, ay, az, gx, gy, gz, qw, qx, qy, qz, cal_status }`. |

---

## I. Recommended New Features (Evaluated & Prioritized)

| # | Feature | Hardware Needed? | Complexity | Value | Dependencies |
|---|---|---|---|---|---|
| 1 | **Handedness + Viewpoint selector & camera-normalized metrics** | Camera only | Low | Critical | Backend CV fix + UI toggle |
| 2 | **Video upload + frame-by-frame & slow-motion playback with synced skeleton** | Camera only | Medium | Critical | OpenCV `VIDEO` mode, Canvas overlay, `<video>` sync |
| 3 | **Batting & Bowling event detection + joint-angle time-series charts** | Camera only | Medium | High | Video landmarks + charting lib (Recharts) |
| 4 | **Separate Batting & Bowling Dashboards + Session History (SQLite)** | Camera only | Medium | High | SQLite/SQLAlchemy, REST endpoints (`/history`, `/report/{id}`) |
| 5 | **Real Pro Benchmark Comparison (Euclidean / Cosine similarity)** | Camera only | Low–Med | High | Curated reference pose/angle JSON dataset + `/compare` endpoint |
| 6 | **Side-by-Side Comparison of two player analyses** | Camera only | Medium | High | Saved history + dual synchronized viewer |
| 7 | **PDF Performance Report Export** | Camera only | Low–Med | High | ReportLab/WeasyPrint (backend) or print-optimized template |
| 8 | **Shot Classification & Bowling Action Classification (CNN-LSTM vs RNN baseline)** | Camera only | High | Very High | Labelled cricket video dataset, PyTorch training & eval pipeline |
| 9 | **Personalized Corrective Drills (mapped dynamically to detected metrics + severity)** | Camera only | Low | High | Refined rule/ML output + drill catalog |
| 10 | **Historical Progress Graphs & Multi-session Tracking** | Camera only | Medium | High | DB + Recharts |
| 11 | **AI-Generated Coaching Explanations (grounded in deterministic metrics)** | Camera only | Med | Med–High | Template engine first; optional fine-tuned/local LLM |
| 12 | **Real-Time IoT Sensor Monitoring & Fusion (ESP32 + MPU6050 + BNO085)** | **Yes (ESP32 + IMUs)** | High | Very High | Hardware, firmware, WebSocket API, calibration |
| 13 | **Bowling Speed Estimation (camera)** | Camera only (≥60–120 fps, calibrated pitch distance) | High | Med | Known pitch length (`20.12 m`), release & bounce frame detection, high error at low FPS |
| 14 | **Ball Speed Measurement (accurate)** | **Yes (Radar / Stereo / High-FPS)** | Very High | High | Standard phone video lacks reliable accuracy; needs Doppler radar or ≥240 fps calibrated cameras |
| 15 | **Real-Time Webcam Pose Analysis** | Camera only | Medium | Medium | MediaPipe Web/WASM or backend WebSocket streaming |

---

## J. Required Modifications (Existing Files)

| File | Action | Required Changes |
|---|---|---|
| `Backend/main.py` | Refactor / Split | Split into modular routers/services (`api/`, `cv/`, `ml/`, `db/`, `iot/`). Fix `atan2` wrap-around, fallback `idx(0,0)` typo, `content_type is None`, EXIF transpose, `player_type` validation, visibility gating (`< 0.5`), body-normalized metrics, async threadpool execution (`def` or `run_in_threadpool`), multi-person selection, explicit `landmarker.close()` in lifespan, magic-byte file validation, restricted CORS, and remove Starlette monkeypatch after pinning compatible versions. |
| `Backend/requirements.txt` | Update | Pin compatible versions (`fastapi`, `starlette<1.0` OR upgrade `fastapi` to match `starlette 1.x`), remove duplicate `opencv-python` conflict, add `sqlalchemy`, `pydantic`, `pytest`, `httpx`, `scikit-learn` (and optional `websockets`/`reportlab` when added). |
| `Backend/cricklm/inference.py` | Fix & Refactor | Fix bowler front-knee left/right mapping, remove injury-diagnosis claim (`line 418`), remove dead code (`angle_severity`, unused imports/vars), stop returning `"CrickLM-10M"` when `_loaded=False` (return `"rule-based-v1"` honestly), return `original_selection` separately without overwriting `player_type`, wire handedness & normalized metrics. |
| `Backend/cricklm/model.py` | Fix (or deprecate/repurpose) | Fix `num_params()` double-counting tied `lm_head`, replace hardcoded `3` with `EOS_ID`, fix `top_p` scatter safety when logits are `-inf`. |
| `Backend/cricklm/dataset.py` | Fix | Replace stride-1 random split with document/sentence-level split to eliminate 98.6% leakage. Add real structured dataset loader for video pose sequences (`CNN-LSTM` / `RNN`). |
| `Frontend/src/App.tsx` | Refactor into modules | Split 2,032-line monolith into `components/`, `pages/`, `services/api.ts`, `types/`, `hooks/`. Fix `PlayerMismatchCard` prop (`original_selection`), `useFadeUp` Rules of Hooks violation, `URL.revokeObjectURL` cleanup, `res.ok` before `res.json()`, responsive CSS layout, dead links, honest landing-page stats, `VITE_API_URL` env var. |
| `Frontend/package.json` + new `tsconfig.json` | Update / Add | Add `typescript`, `tsconfig.json`, `tsc --noEmit` script, and charting/PDF libs when needed (`recharts`, etc.). |
| `Frontend/index.html` | Fix | Update `<title>CricIQ</title>` → `<title>CrickIQ</title>`. |
| Root `.gitignore` | Add | Ignore `__pycache__/`, `*.pyc`, `Frontend/dist/`, `.env`, `*.db`, `*.pt` (or use Git LFS for `pose_landmarker_full.task`). |
| `README.md` | Update | Align docs honestly with implemented features, real endpoints, and roadmap items. |

### What Should Be Removed or Replaced
- **Remove from git tracking:** `Backend/__pycache__/`, `Backend/cricklm/__pycache__/`, `Frontend/dist/` (add root `.gitignore` + `git rm --cached`).
- **Uninstall conflicting package:** `opencv-python` (keep only `opencv-python-headless` for backend).
- **Replace:** Fake `setTimeout` auth with real backend auth (or remove login gate until ready); unsubstantiated hero metrics (`"98% Accuracy"`, `"2.4s"`, `"10M"`); false `"CrickLM-10M"` label when running rule-based; `"increases injury risk"` medical phrasing; Starlette monkeypatch after version alignment.
- **Re-scope `CrickLM`:** Keep `model.py`/`tokenizer.py` only if you genuinely intend to train a coaching-text LM on real data; otherwise prioritize `CNN-LSTM` + `RNN` baseline on MediaPipe landmark sequences as defined in your Zeroth Review PPT.

---

## K. Prioritized Implementation Roadmap

### Phase 1: Critical Bug Fixes & Repo Hygiene
| Task | Priority | Complexity | Files Affected | Dependencies | Expected Outcome & Acceptance Criteria |
|---|---|---|---|---|---|
| 1.1 Fix `atan2` shoulder/hip angle & player-type logic | Critical | Low | `Backend/main.py`, `Backend/cricklm/inference.py` | None | Front-on `shoulder_alignment_angle_deg` is `~0°–35°` (not `147°–166°`). `virat_test.jpg` & `Dhoni test 2.jpg` classify as `batsman` or respect user selection. |
| 1.2 Fix `original_selection` mismatch UI bug | Critical | Low | `Backend/cricklm/inference.py`, `Frontend/src/App.tsx` | 1.1 | `PlayerMismatchCard` shows the actual user-selected type vs detected type. |
| 1.3 Fix runtime crashes (`fallback`, `content_type=None`, `player_type` validation, EXIF transpose) | Critical | Low | `Backend/main.py` | None | No unhandled 500s on missing content-type, invalid `player_type`, or missing `.task` model; rotated mobile photos analyzed upright. |
| 1.4 Remove false `"CrickLM-10M"` & medical injury claims + hero fake stats | Critical | Low | `inference.py`, `main.py`, `App.tsx` | None | API reports `"rule-based-v1"` when no checkpoint loaded; zero injury-diagnosis claims; landing stats accurate. |
| 1.5 Align FastAPI/Starlette/OpenCV dependencies & remove monkeypatch | High | Low | `Backend/requirements.txt`, `Backend/main.py` | None | Clean startup without monkeypatch or dual OpenCV packages. |
| 1.6 Fix Frontend Rules of Hooks, `res.ok` parsing, `revokeObjectURL`, add root `.gitignore` | High | Low | `Frontend/src/App.tsx`, `.gitignore` | None | Zero React hook violations, no blob memory leaks, clean git status. |

### Phase 2: Complete Existing Full-Stack Functionality
| Task | Priority | Complexity | Files Affected | Dependencies | Expected Outcome & Acceptance Criteria |
|---|---|---|---|---|---|
| 2.1 Add handedness, 3D `pose_world_landmarks`, visibility `< 0.5` gating & body-normalized metrics | High | Medium | `Backend/main.py`, `inference.py`, `App.tsx` | Phase 1 | `head_offset` & `wrist_height` invariant to crop/resolution; bowler front knee maps to LEFT knee for right-arm bowlers. |
| 2.2 Modularize Backend (`api/`, `cv/`, `ml/`, `db/`) & Frontend (`pages/`, `components/`, `services/`) + add `tsconfig.json` | High | Medium | Backend & Frontend trees | Phase 1 | Clean separation of concerns; `tsc --noEmit` passes with 0 errors. |
| 2.3 Video upload & MediaPipe `RunningMode.VIDEO` pipeline | High | High | New `Backend/cv/video_processor.py`, `POST /analyze/video`, `App.tsx` | 2.1, 2.2 | Processes `.mp4`/`.mov` clip, extracts per-frame 33 landmarks, detects key frames, returns synced annotated playback/angle series. |
| 2.4 Database persistence (SQLite + SQLAlchemy) & Session History endpoints | High | Medium | New `Backend/db/`, `/history`, `/report/{id}` | 2.2 | Every analysis saved and retrievable across restarts. |
| 2.5 Real Auth (JWT + bcrypt) OR clean guest-first dashboard | Medium | Medium | `Backend/api/auth.py`, `LoginPage`/`SignUpPage` | 2.4 | Real register/login/logout with hashed passwords (no `setTimeout` mock). |
| 2.6 Fix responsive mobile layout, dead links & `VITE_API_URL` | Medium | Low | `Frontend/src/` | 2.2 | Works cleanly at `375px` mobile and desktop widths. |

### Phase 3: AI/ML Improvements (Aligned with Zeroth Review PPT)
| Task | Priority | Complexity | Files Affected | Dependencies | Expected Outcome & Acceptance Criteria |
|---|---|---|---|---|---|
| 3.1 Assemble & document labelled cricket dataset (shot & bowling classes) | Critical (for ML) | High | `Backend/ml/data/` | 2.3 | Structured dataset split **by player/video clip** (zero leakage!). |
| 3.2 Implement RNN baseline & CNN-LSTM / BiLSTM sequence classifiers | High | High | New `Backend/ml/models/`, `Backend/ml/train.py` | 3.1 | Reproducible seeded training for both batting & bowling models. |
| 3.3 Evaluation & Reporting Suite | High | Medium | New `Backend/ml/evaluate.py` | 3.2 | Logs Accuracy, Precision, Recall, F1, Confusion Matrix, per-class metrics — **stored in `logs/` and surfaced accurately in docs/UI**. |
| 3.4 Integrate trained model inference + confidence thresholds into FastAPI | High | Medium | `Backend/ml/inference.py`, `Backend/main.py` | 3.2, 3.3 | `/analyze/video` returns actual ML class predictions + probabilities alongside biomechanical metrics. |
| 3.5 Fix `dataset.py` leakage & `model.py` bugs (if keeping `CrickLM` text layer) | Low | Low | `Backend/cricklm/` | 3.1 | Zero overlapping tokens across train/val; accurate param count. |

### Phase 4: IoT Integration (ESP32 + MPU6050 + BNO085)
| Task | Priority | Complexity | Files Affected | Dependencies | Expected Outcome & Acceptance Criteria |
|---|---|---|---|---|---|
| 4.1 ESP32 firmware (I2C polling, ±16g/±2000°/s, calibration, WebSocket JSON stream) | High (for IoT) | High | New `iot/firmware/` | Physical hardware | Stable `100–200 Hz` packet stream with timestamps & calibration status. |
| 4.2 FastAPI WebSocket ingestion, buffer & REST session retrieval | High (for IoT) | Medium | New `Backend/iot/`, `/ws/iot`, `/iot/sessions` | 2.4, 4.1 | Live telemetry ingested, validated, and persisted to SQLite. |
| 4.3 Video–IMU timestamp sync & sensor fusion | Medium | High | `Backend/cv/`, `Backend/iot/` | 2.3, 4.2 | Tap/impact peak aligns IMU sample index to video frame within `< 30ms`. |
| 4.4 Real-time IoT Monitoring UI | Medium | Medium | New `Frontend/src/pages/IoTDashboard.tsx` | 4.2 | Live plots of accel, gyro, orientation, and calibration state. |

### Phase 5: Advanced Features
| Task | Priority | Complexity | Files Affected | Dependencies | Expected Outcome & Acceptance Criteria |
|---|---|---|---|---|---|
| 5.1 Pro Reference Benchmark DB + Euclidean/Cosine `/compare` | High | Medium | `Backend/ml/benchmarks/`, `POST /compare` | 2.1, 2.4 | Real numeric similarity scores & joint-angle deltas vs reference pros. |
| 5.2 Side-by-side comparison viewer & slow-motion frame scrubber | Medium | Medium | `Frontend/src/components/CompareView.tsx` | 2.3, 2.4 | Synchronized dual playback + angle delta table. |
| 5.3 Separate Batting & Bowling Dashboards + progress graphs | Medium | Medium | `Frontend/src/pages/` | 2.4 | Multi-session score & joint-angle trend charts. |
| 5.4 PDF Performance Report export | Medium | Low–Med | `Backend/api/report.py` or print view | 2.4 | Downloadable report with annotated frame, metrics, defects & drills. |
| 5.5 Grounded AI coaching explanation layer | Low | Medium | `Backend/ml/coach.py` | 3.4 | Explanations strictly reference measured values (zero hallucinations). |

### Phase 6: Testing, Optimization & Deployment
| Task | Priority | Complexity | Files Affected | Dependencies | Expected Outcome & Acceptance Criteria |
|---|---|---|---|---|---|
| 6.1 Automated Backend & ML test suite (`pytest` + `httpx`) | High | Medium | New `Backend/tests/` | Phase 1–3 | Tests cover `/health`, `/analyze`, error cases, angle math, handedness, player detection, and leakage checks. |
| 6.2 Frontend smoke tests & CI workflow (GitHub Actions) | Medium | Low–Med | `.github/workflows/ci.yml` | 2.2 | Automated `tsc`, `vite build`, and `pytest` on every PR. |
| 6.3 Security hardening (CORS allowlist, magic-byte check, rate limits, auth audit) | High | Low–Med | `Backend/` | 2.5 | Fails closed on spoofed files; restricts origins via env var. |
| 6.4 Deployment configs (`Dockerfile`, `render.yaml`, `vercel.json`) & honest `README.md` | Medium | Low | Root configs, `README.md` | Phases 1–5 | Reproducible local & cloud deployment. |

---

## Verification Test Log (Executed 2026-12-25)

| Check | Command / Input | Result |
|---|---|---|
| Git status & tracked artifacts | `git status`, `git ls-files` | Clean working tree; `__pycache__/*.pyc`, `Frontend/dist/`, and `pose_landmarker_full.task` confirmed tracked |
| Frontend production build | `vite build` → scratch outDir | **PASS** (`30` modules, `202.75 kB` JS / `60.33 kB` gzip, `1.26s`) |
| TypeScript tooling check | `Test-Path tsconfig.json`, `typescript` | **MISSING** (`False` / `False`) |
| Python dependency audit | `importlib.metadata` | **DRIFT**: `fastapi 0.115.0` + `starlette 1.7.0`, dual OpenCV (`headless 4.13.0.92` + `4.12.0.88`), no IoT/Firebase libs |
| `CrickLM` parameter audit | `CrickLM(CrickLMConfig())` | `config.num_params()` = `8,853,504`; actual unique params = **`6,813,696`** (`2,039,808` diff) |
| `dataset.py` corpus & leakage | `build_corpus()` + `make_dataloader()` | `8,592` chars / `1,529` tokens / `565` words; **`138/140 (98.6%)` val windows adjacent to train** (`127/128` token overlap) |
| `GET /health` function call | `main.health()` | **PASS** (`status: ok`, `mediapipe_model: True`) |
| `POST /analyze` — `virat_test.jpg` | `1280×1821 → 759×1080` (real batting shot) | Pose detected (`0.10s`, 33 raw / 13 kept); **`shoulder_angle=152.4°`**, **`wrist_h=0.71`**, **MISCLASSIFIED as `bowler` (0.64, mismatch=True)** |
| `POST /analyze` — `Dhoni_test.jpg` | `660×555` (real batting stance) | Pose detected (`0.09s`, **7 landmarks `vis < 0.5`** incl. ankle #28); `shoulder_angle=166.2°`, `head_off=-131px`, `stance_ratio=0.368`; classified `batsman` (0.56) |
| `POST /analyze` — `Dhoni test 2.jpg` | `736×1308 → 607×1080` (real lofted shot + wicketkeeper) | Pose detected (`0.09s`, 3 landmarks `vis < 0.5` incl. ankle #28); **`shoulder_angle=147.8°`**, **MISCLASSIFIED as `bowler` (0.71, mismatch=True)** |
| Blank image test | `480×640` black frame | **PASS** (`detected: False`, `"No human pose detected in image."`) |
| Heuristic fallback test | `get_landmarker = lambda: None` | **FAIL** (`TypeError: 'int' object is not callable` at `main.py:192`) |
| `content_type=None` test | `main.analyze(UploadFile(headers={}))` | **FAIL** (`AttributeError: 'NoneType' object has no attribute 'startswith'` at `main.py:365`) |
| **Not testable (unavailable)** | Video pipeline, trained CNN/LSTM/RNN metrics, DB ops, ESP32/MPU6050/BNO085 hardware, real auth API | Not implemented / hardware & datasets unavailable |
