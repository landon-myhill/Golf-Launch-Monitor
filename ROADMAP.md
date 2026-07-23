# Roadmap

Target product: point an iPhone at the ball from the side, hit a shot, read
ball speed / launch angle / spin on the screen a second later.

Accuracy targets (per shot, vs. a commercial launch monitor):
ball speed ±2%, launch angle ±1°, spin ±5% within the measurable range.

## Where we are (2026-07-13)

Phase 1 core is done and verified on synthetic video:

- End-to-end Python pipeline: impact detection → tracking → scale
  calibration → speed/angle/spin, with confidence scores and honest
  degradation notes (anchor fallback for fast shots, blur handling,
  spin Nyquist reporting).
- Dot-fused spin disambiguation: measurable spin doubled to 30×fps rpm
  (7200 at 240fps) using the two-size dot marking (spec v2).
- Motion-blur tolerance: streak-centroid detection keeps speed/angle valid
  at 1/480s shutter; spin degrades explicitly, never silently.
- 41 pytest tests + the multi-scenario accuracy sweep, all green.

## Phase 1 remainder — real-footage validation (highest priority)

The entire pipeline is validated only on synthetic renders. Everything else
in this roadmap is gated on this step, because it will reshuffle priorities.

### Phase 1a — unmarked balls (speed + launch angle only)

Zero prep: any white ball works. Spin correctly comes back NaN with a note
(mark-contrast guard prevents hallucinated spin from ball shading).

1. Film per the capture protocol below — the ball marking is the only step
   that can be skipped.
2. Run `python main.py --video <clip> --out out/shot.json --debug-video
   out/dbg.mp4`; check the green circle tracks the ball in the debug video.
3. Compare speed/angle against any reference available (range radar, sim).
4. Exit criteria: speed within ±2% and angle within ±1° on clean captures,
   or failure modes triaged. This de-risks detection, impact finding, and
   calibration before investing in marked-ball spin work.

### Phase 1b — marked balls (adds spin)

1. Mark 3-5 balls per `shared/ball-marking-spec` (v2: 8mm + 4mm dots).
2. Capture protocol (iPhone, 240fps slo-mo):
   - Side-on, tripod, 2-3 m from the ball line, ball starting in the
     rear third of the frame (fast shots need the full width).
   - Bright, even light; outdoor daylight or ≥2 LED panels indoors.
     Slow-mo auto-exposure will pick a short shutter in good light — check
     a test clip for streaking before a full session.
   - 10+ shots each: driver, mid-iron, wedge; note club used per clip.
   - Reference readings from a commercial monitor (range Trackman/GCQuad
     session) for the same shots, or at minimum radar ball speed.
3. Run `python main.py --video <clip> --debug-video out/dbg.mp4` per clip;
   triage failures with the annotated video.
4. Expected work items this surfaces: Hough parameter auto-tuning from the
   resting ball, exposure/white-balance drift, non-uniform backgrounds, hand
   shake (gyro roll correction sign check), rolling-shutter skew.
5. Exit criteria: ≥80% of clean captures produce speed/angle within target
   vs. reference; failure modes of the rest are understood and ticketed.

## Phase 2 — learned detector (YOLOv8-nano → Core ML)

Classical detection will not survive driving ranges, grass, or logos.

1. Pretrain on synthetic: `python training/generate_dataset.py --count 5000`,
   train YOLOv8n (`ultralytics`), classes ball/dot_primary/dot_secondary.
2. Label 300-500 real frames from Phase 1 footage (CVAT or Roboflow);
   fine-tune. Keep the val split real-only.
3. Implement `detection/model.py::YoloDetector` (same `FrameDetection`
   contract; line angle still comes from the classical mark-mask step run
   inside the YOLO ball box).
4. Export to Core ML (`yolo export format=coreml`), verify parity on a
   held-out clip set (Python ONNX/CoreML runner).
5. Exit criteria: detector ≥99% ball recall on impact windows in real
   footage, dots recall ≥90%, <8ms/frame on iPhone-class NPU.

## Phase 3 — iOS app (capture → on-device processing → display)

Build after Phase 1 proves the pipeline on real video; port with the Python
implementation as the reference (same module boundaries, golden-file tests).

- **Capture**: AVFoundation, 1080p@240fps, locked focus/exposure with shutter
  ≤1/1000s preference; CoreMotion roll sampled at capture; ring buffer with
  impact-triggered clip extraction (reuse the tile-MAD impact detector — it
  is cheap enough to run live).
- **Processing**: port of tracking/calibration/metrics in Swift (Accelerate),
  Core ML detector from Phase 2 with the classical detector as fallback;
  golden tests comparing Swift output to Python output on the same clips.
- **UX v1**: shot list with speed/angle/spin + confidence, per-shot debug
  overlay video, session export (JSON/CSV). Show the pipeline `notes` —
  they are user guidance (framing, lighting, spin limits).
- Exit criteria: same numbers as the Python pipeline ±0.5% on golden clips;
  shot-to-display latency <3s.

## Phase 4 — beyond v1

- **Spin axis / side spin**: track both dots' 3D pose on the sphere
  (the marking already supports it); unlocks draw/fade readout.
- ~~**Carry estimation**~~ — done early (`metrics/carry.py`): drag + Magnus
  model fit to launch-monitor anchors, with assumed-spin fallback for
  unmarked balls. Remaining: validate carries against real range data and
  add wind/altitude inputs.
- **Higher-fps capture** (some Androids do 480fps): extends spin range to
  14400 rpm — full wedge coverage.
- **No-marking mode** (logo-tracking spin): research spike; big usability
  win if feasible.

## Standing engineering rules

- Every accuracy-affecting change must keep `python -m pytest tests/` and
  `python sweep.py` green; add a scenario when a new failure mode is found.
- The synthetic generator must stay honest (sub-pixel supersampled
  rendering); when real footage disagrees with synthetic results, extend the
  generator to reproduce the discrepancy before fixing the pipeline.
- Degrade loudly: any unmeasurable quantity is NaN + note + low confidence,
  never a plausible-looking wrong number.
