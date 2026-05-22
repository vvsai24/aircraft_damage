"""YOLO-based aircraft damage detector.

Loads the trained YOLOv11 model and runs it on an aircraft image to find
damage bounding boxes. Also produces an annotated image with the boxes
drawn on for display in the UI.
"""

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image
from ultralytics import YOLO

WEIGHTS_PATH = "best.pt"
# Order matches data.yaml in the training dataset.
CLASS_NAMES = ["crack", "dent", "missing-head", "paint-off", "scratch"]
DEFAULT_CONFIDENCE_THRESHOLD = 0.25

# Lazy global so we only load the 19MB model once per app session.
_model: YOLO | None = None


def _get_model() -> YOLO:
    global _model
    if _model is None:
        _model = YOLO(WEIGHTS_PATH)
    return _model


@dataclass
class Detection:
    damage_class: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixels


@dataclass
class DetectionResult:
    detections: list[Detection]
    annotated_image_bytes: bytes  # PNG with predicted boxes drawn on


def detect_damage(
    image_bytes: bytes,
    confidence: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> DetectionResult:
    """Run YOLO on an image; return detections plus an annotated copy of the image."""
    model = _get_model()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    results = model.predict(source=image, conf=confidence, verbose=False)
    result = results[0]

    detections: list[Detection] = []
    for box in result.boxes:
        cls_id = int(box.cls.item())
        detections.append(
            Detection(
                damage_class=(
                    CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}"
                ),
                confidence=float(box.conf.item()),
                bbox=tuple(int(v) for v in box.xyxy[0].tolist()),
            )
        )

    # Ultralytics returns BGR; convert to RGB for correct colors in the UI.
    annotated_bgr = result.plot()
    annotated_rgb = annotated_bgr[..., ::-1]
    buf = io.BytesIO()
    Image.fromarray(annotated_rgb).save(buf, format="PNG")

    return DetectionResult(
        detections=detections,
        annotated_image_bytes=buf.getvalue(),
    )
