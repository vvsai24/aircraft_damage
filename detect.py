import io
from dataclasses import dataclass

from PIL import Image
from ultralytics import YOLO

WEIGHTS_PATH = "best.pt"
CLASS_NAMES = ["crack","dent","missing-head","paint-off","scratch"]
DEFAULT_CONFIDENCE_THRESHOLD = 0.25

@dataclass
class Detection:
    damage_class: str
    confidence: float
    bbox: tuple[int, int, int, int]


@dataclass
class DetectionResult:
    detections: list[Detection]
    annotated_image_bytes: bytes

model = YOLO(WEIGHTS_PATH)

def detect_damage(image_bytes,confidence=DEFAULT_CONFIDENCE_THRESHOLD):
    image=Image.open(io.BytesIO(image_bytes)).convert("RGB")

    results=model.predict(source=image,conf=confidence,verbose=False)
    result=results[0]

    detections = []
    for box in result.boxes:
        cls_id = int(box.cls.item())
        detections.append(
            Detection(
                damage_class=CLASS_NAMES[cls_id],
                confidence=float(box.conf.item()),
                bbox=tuple(int(v) for v in box.xyxy[0].tolist()),

            )
        )
    annotated_bgr = result.plot()
    annotated_rgb = annotated_bgr[..., ::-1]
    buf = io.BytesIO()
    Image.fromarray(annotated_rgb).save(buf, format="PNG")

    return DetectionResult(
        detections=detections,
        annotated_image_bytes=buf.getvalue(),
    )




