"""YOLOv8-nano detection backend.

Not implemented in this iteration; left as an explicit stub so the wiring is
visible. When we train a model (Roboflow/CVAT labels -> Ultralytics export),
fill in `_load_model` and `detect_frame` so this is a drop-in replacement
for `ClassicalDetector`.

The output contract is `detection.types.FrameDetection`; keep it that way so
the rest of the pipeline doesn't change when we swap detectors.
"""

from __future__ import annotations

from .types import FrameDetection


class YoloDetector:
    def __init__(self, weights_path: str) -> None:
        self.weights_path = weights_path
        # self._model = self._load_model(weights_path)
        raise NotImplementedError(
            "YOLO backend not wired up yet. Use the classical detector for now."
        )

    def detect_frame(self, frame_bgr, frame_index: int) -> FrameDetection:  # pragma: no cover
        raise NotImplementedError
