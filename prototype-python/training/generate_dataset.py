"""Render a synthetic YOLO dataset for detector pretraining.

Generates randomized frames of the marked ball (position, size, mark phase,
background level/noise, brightness, optional motion-blur streaks) and writes
Ultralytics-format labels:

    <out>/images/{train,val}/*.png
    <out>/labels/{train,val}/*.txt
    <out>/dataset.yaml

Classes: 0=ball, 1=dot_primary, 2=dot_secondary. The equator line is not a
box-shaped feature and is left to the classical stage (or a future
keypoint/OBB head).

Synthetic pretraining gets the model to converge quickly; fine-tuning on a
few hundred labeled REAL frames is still required before accuracy claims
(see ROADMAP.md phase 2).

Usage:
    python training/generate_dataset.py --out out/dataset --count 2000
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_generator():
    path = os.path.join(_HERE, "test-data", "generate_synthetic.py")
    spec = importlib.util.spec_from_file_location("generate_synthetic", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GEN = _load_generator()


def _render_sample(rng: np.random.Generator, width: int, height: int):
    """One randomized frame plus its labels [(class_id, cx, cy, bw, bh), ...]
    in normalized YOLO coordinates."""
    # Randomized background: level + noise, occasional vertical gradient to
    # mimic uneven indoor lighting.
    level = int(rng.integers(60, 160))
    frame = np.full((height, width, 3), level, dtype=np.uint8)
    noise = rng.integers(-6, 7, size=(height, width, 1), dtype=np.int16)
    frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        gradient = np.linspace(0, rng.integers(-40, 41), height, dtype=np.int16)
        frame = np.clip(
            frame.astype(np.int16) + gradient[:, None, None], 0, 255
        ).astype(np.uint8)

    r = int(rng.integers(12, 61))
    cx = float(rng.uniform(r + 4, width - r - 4))
    cy = float(rng.uniform(r + 4, height - r - 4))
    line_angle = float(rng.uniform(-math.pi, math.pi))

    geom = GEN._draw_ball(frame, cx, cy, r, line_angle)
    if geom is None:
        return None

    # Optional motion blur: average shifted renders along a random direction.
    if rng.random() < 0.3:
        streak_px = float(rng.uniform(0.5, 3.0)) * r
        direction = float(rng.uniform(-math.pi, math.pi))
        n_sub = 7
        acc = np.zeros_like(frame, dtype=np.float32)
        for j in range(n_sub):
            t = streak_px * (j / (n_sub - 1) - 0.5)
            sub = np.full((height, width, 3), level, dtype=np.uint8)
            sub_noise = rng.integers(-6, 7, size=(height, width, 1), dtype=np.int16)
            sub = np.clip(sub.astype(np.int16) + sub_noise, 0, 255).astype(np.uint8)
            GEN._draw_ball(
                sub,
                cx + math.cos(direction) * t,
                cy + math.sin(direction) * t,
                r,
                line_angle,
            )
            acc += sub
        frame = (acc / n_sub).astype(np.uint8)
        # Blurred marks aren't labelable; keep only the ball with the streak
        # extent as its box.
        half_w = abs(math.cos(direction)) * streak_px / 2 + r
        half_h = abs(math.sin(direction)) * streak_px / 2 + r
        labels = [(0, cx, cy, 2 * half_w, 2 * half_h)]
    else:
        labels = [(0, cx, cy, 2.0 * r, 2.0 * r)]
        for class_id, key in ((1, "primary"), (2, "secondary")):
            d = geom["dots"][key]
            labels.append((class_id, d["cx"], d["cy"], 2.0 * d["radius_px"], 2.0 * d["radius_px"]))

    norm = [
        (cid, x / width, y / height, bw / width, bh / height)
        for cid, x, y, bw, bh in labels
    ]
    return frame, norm


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Synthetic YOLO dataset generator")
    p.add_argument("--out", required=True)
    p.add_argument("--count", type=int, default=2000)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=640)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv if argv is not None else sys.argv[1:])

    rng = np.random.default_rng(args.seed)
    for split in ("train", "val"):
        os.makedirs(os.path.join(args.out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(args.out, "labels", split), exist_ok=True)

    n_val = int(round(args.count * args.val_fraction))
    written = 0
    while written < args.count:
        sample = _render_sample(rng, args.width, args.height)
        if sample is None:
            continue
        frame, labels = sample
        split = "val" if written < n_val else "train"
        stem = f"{written:06d}"
        cv2.imwrite(os.path.join(args.out, "images", split, stem + ".png"), frame)
        with open(
            os.path.join(args.out, "labels", split, stem + ".txt"), "w", encoding="utf-8"
        ) as f:
            for cid, x, y, w, h in labels:
                f.write(f"{cid} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
        written += 1

    with open(os.path.join(args.out, "dataset.yaml"), "w", encoding="utf-8") as f:
        f.write(
            "path: .\n"
            "train: images/train\n"
            "val: images/val\n"
            "names:\n"
            "  0: ball\n"
            "  1: dot_primary\n"
            "  2: dot_secondary\n"
        )
    print(f"wrote {written} samples to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
