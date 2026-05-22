"""Aircraft damage analysis via Google Gemini vision.

Sends an aircraft image to Gemini and gets back a structured inspection
report: each damage found, its location, severity, and a recommended action.
"""

import os
from enum import Enum

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from detector import Detection

MODEL = "gemini-2.5-flash"

SYSTEM_PROMPT = """You are an experienced aircraft maintenance inspector reviewing \
photographs of aircraft for visible damage.

Examine the image carefully and identify any visible damage to the aircraft \
structure or surface. For each distinct damage you find, report:
- damage_type: the kind of damage (e.g. dent, crack, corrosion, paint loss, \
scratch, lightning strike, missing fastener, bird strike, hail damage)
- location: where on the aircraft it is (e.g. left wing leading edge, fuselage \
near door 2L, nose radome, vertical stabilizer)
- severity: how serious it appears
- confidence: your confidence that this is genuine damage (low / medium / high)
- description: a short factual description of what you see
- recommended_action: what a maintenance team should do next (e.g. \
"monitor at next scheduled check", "non-destructive inspection required before \
flight", "ground aircraft, structural repair needed")

Important rules:
- If the image does not show an aircraft, set aircraft_visible to false.
- If the aircraft looks undamaged, set damage_present to false and leave \
damages empty.
- Be honest about uncertainty. Photographs can be misleading - reflections, \
dirt, and shadows are not damage. Use the confidence field.
- You are an assistive triage tool, not a certifying authority. Your \
recommendations support a human inspector; they do not replace one."""

USER_INSTRUCTION = (
    "Inspect this aircraft image and report any visible damage following your "
    "instructions."
)

# Image types Gemini accepts that Streamlit's uploader produces.
SUPPORTED_MEDIA_TYPES = {"image/jpeg", "image/png", "image/webp"}


class Severity(str, Enum):
    none = "none"
    minor = "minor"
    moderate = "moderate"
    severe = "severe"
    critical = "critical"


class Confidence(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class DamageItem(BaseModel):
    damage_type: str = Field(description="The kind of damage observed.")
    location: str = Field(description="Where on the aircraft the damage is.")
    severity: Severity
    confidence: Confidence
    description: str = Field(description="Short factual description of what is visible.")
    recommended_action: str = Field(description="What maintenance should do next.")


class InspectionResult(BaseModel):
    aircraft_visible: bool = Field(description="Whether an aircraft is visible in the image.")
    damage_present: bool = Field(description="Whether any damage was found.")
    damages: list[DamageItem]
    overall_assessment: str = Field(
        description="A brief plain-language summary of the aircraft's condition."
    )


def _format_detections(detections: list[Detection]) -> str:
    """Format YOLO detections as prompt context Gemini can reason about."""
    if not detections:
        return ""
    lines = [
        f"- {d.damage_class} (model confidence {d.confidence:.0%}) "
        f"at pixel box (x1={d.bbox[0]}, y1={d.bbox[1]}, x2={d.bbox[2]}, y2={d.bbox[3]})"
        for d in detections
    ]
    return (
        "\n\nA specialized aircraft damage detection model has flagged the "
        "following regions in this image:\n"
        + "\n".join(lines)
        + "\n\nUse these detections as primary input — they were produced by a "
        "model trained specifically on aircraft damage. Also report any "
        "additional damage you can see that the detector may have missed."
    )


def analyze_image(
    image_bytes: bytes,
    media_type: str,
    detections: list[Detection] | None = None,
    client: genai.Client | None = None,
) -> InspectionResult:
    """Analyze a single aircraft image and return a structured inspection result.

    If `detections` is provided (from the YOLO detector), they are passed to
    Gemini as additional context so the advisory is grounded in the trained
    model's findings.
    """
    if media_type not in SUPPORTED_MEDIA_TYPES:
        raise ValueError(
            f"Unsupported image type '{media_type}'. "
            f"Use one of: {', '.join(sorted(SUPPORTED_MEDIA_TYPES))}."
        )

    client = client or genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))

    image_part = types.Part.from_bytes(data=image_bytes, mime_type=media_type)
    prompt = USER_INSTRUCTION + _format_detections(detections or [])

    response = client.models.generate_content(
        model=MODEL,
        contents=[image_part, prompt],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=InspectionResult,
        ),
    )

    if response.parsed is None:
        raise RuntimeError(
            "Gemini did not return a parseable inspection result. "
            "The image may have been blocked or the response was malformed."
        )
    return response.parsed
