# Python prototype

End-to-end CV pipeline that turns a 240fps side-camera video of a marked golf
ball into ball speed, launch angle, and spin rate.

## Pipeline

```
video ──► detect ──► impact frame ──► track 6-10 frames
                                             │
                                             ├─► scale calibration (ball diameter)
                                             ├─► speed       (cm/frame * 240 fps)
                                             ├─► launch angle (linear fit, gyro-corrected)
                                             └─► spin rate   (equator-line orientation Δ)
```

## Modules

- `detection/` — detect ball, equator line, and dots. Two backends:
  - `classical.py` — Hough circles + color/intensity thresholding. Used during
    bring-up so the pipeline runs before any model is trained.
  - `model.py` — YOLOv8-nano backend (stub; not implemented yet).
- `tracking/` — impact-frame detection, ball tracking across post-impact
  frames, intensity-weighted sub-pixel centroid.
- `calibration/` — pixel-to-mm scale from the ball's known 42.67 mm diameter;
  gyroscope tilt correction.
- `metrics/` — ball speed, launch angle, spin rate from tracked detections.
- `test-data/` — sample videos and a synthetic generator with known ground
  truth.

## Run end-to-end

```
python main.py --video test-data/sample.mp4 --out out/result.json --debug-video out/debug.mp4
```

## Detection backends

The `--detector` flag selects which backend runs:

- `classical` (default) — no training data needed; works on clean indoor
  footage with the marked ball.
- `yolo` — loads a Core ML / PyTorch YOLOv8-nano model (`--weights` required).
  Not implemented in this iteration; the entry point is stubbed so we can
  swap it in later without touching the rest of the pipeline.

## Outputs

Per shot: ball speed (mph/m/s), launch angle (deg), spin (rpm, when marked),
and **estimated carry** (yd, with low/high band, apex, flight time) from a
drag + Magnus flight model fit to launch-monitor anchor data
(`metrics/carry.py`). With an unmarked ball, carry uses a typical-spin
assumption for the measured ball speed and says so in `notes`.

## Tests and validation

```
python -m pytest tests/          # unit + end-to-end tests (~10s)
python sweep.py                  # accuracy sweep across a shot matrix
```

`sweep.py` renders a matrix of synthetic shots (driver through chip, plus
120fps capture) and checks speed ±2%, angle ±1°, spin ±5% per shot.

## Known limits (v1)

- **Spin Nyquist**: with the two-size dot marking identified every frame,
  spin is unambiguous below `30 × fps` rpm (7200 rpm at 240fps); line-only
  it halves to `15 × fps`. Spin beyond the reported `spin_nyquist_rpm`
  wraps down — extreme wedges (8000+ rpm) need >240fps capture.
- **Fast shots**: a ball that crosses the field of view in one frame yields a
  single post-impact detection; speed then falls back to the pre-impact rest
  position and is a lower bound (flagged in `notes`, confidence ≤ 0.5). Frame
  the shot so the ball starts near the frame edge to avoid this.
- **Motion blur**: streaked balls (slow shutter) keep valid speed/angle via
  streak centroids, but surface marks smear, so spin comes back NaN with a
  note. Simulate with `generate_synthetic.py --shutter-fraction 0.5`.
- **Unmarked balls**: fully supported for speed + launch angle; spin returns
  NaN with a note (a contrast guard stops ball shading from being mistaken
  for marks). Simulate with `generate_synthetic.py --unmarked`.
- **Synthetic-only validation**: no real 240fps footage has been run yet —
  see ROADMAP.md phase 1 for the capture protocol (phase 1a needs no
  ball marking at all).

## Training (phase 2 prep)

`python training/generate_dataset.py --out out/dataset --count 5000` renders
a randomized YOLO dataset (ball + primary/secondary dot classes) for
pretraining the learned detector before fine-tuning on real labeled frames.
