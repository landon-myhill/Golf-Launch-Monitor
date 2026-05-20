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
- `yolo` — loads a Core ML / PyTorch YOLOv8-nano model. Not implemented in
  this iteration; the entry point is stubbed so we can swap it in later
  without touching the rest of the pipeline.
