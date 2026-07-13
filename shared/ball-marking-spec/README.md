# Ball Marking Spec

The launch monitor assumes a standard white golf ball (1.68 in / 42.67 mm
diameter, USGA conforming) marked with a fixed visual pattern. Detection and
spin measurement depend on this pattern, so mark the ball consistently.

## Pattern

```
              dot
               .
       ___________________
      /         |         \
     /          |          \
    |     ======|======     |   <- equator line (thick black band)
     \          |          /
      \_________|_________/
               .
              dot
```

- **Equator line** — one continuous black band ~5 mm wide running fully around
  the ball's equator. Use a permanent marker over a paper-tape template, or a
  dedicated stencil. Aim for a uniform thickness; thinner lines reduce angle
  measurement precision, thicker ones blur into the dots.
- **Two dots of DIFFERENT sizes** — a **primary dot ~8 mm** and a **secondary
  dot ~4 mm** in diameter, on opposite poles of the ball (90° from the
  equator-line plane). The size difference is essential: two *identical*
  opposite dots are themselves 180°-symmetric and add no information. With
  distinguishable dots, the tracker follows the primary dot's bearing around
  the ball center through full 2π rotations, doubling the unambiguous spin
  range (from 15×fps to 30×fps rpm — 3600 → 7200 rpm at 240 fps).
- **Color** — flat black ink on a white ball gives the highest contrast for
  both detection and thresholding fallbacks.

## Alignment before each shot

Place the ball so the **equator line points at the target** (pole-to-pole axis
runs left-right relative to the target line). One of the dots should face the
camera. This puts the equator line broadside to the camera, where its
in-image rotation directly encodes backspin.

If the pole-to-pole axis is not aligned to the target line, the spin axis
recovered by v1 will be biased — alignment is the user's responsibility in v1.

## Why this pattern

- The equator line is a single high-contrast 1D feature whose image-plane
  angle changes linearly with backspin, so spin rate reduces to tracking line
  orientation across frames. Its precision sets the spin precision.
- The primary/secondary dot pair breaks the equator line's 180° symmetry so
  the tracker can tell a half-rotation from a full one when the ball spins
  fast. The line provides precision; the primary dot's coarse bearing selects
  which half-turn branch the line measurement is on.
- All marks are large enough to survive sub-pixel detection at typical phone
  camera resolutions (1080p) at the ball's resting size.

## Out of scope (v1)

- Recovering full 3D spin axis (draw/fade) — would require tracking both dots
  in 3D pose. The pattern supports this extension; the v1 pipeline does not
  use it.
