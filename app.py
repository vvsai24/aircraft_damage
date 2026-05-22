"""Aircraft Damage Inspector - Streamlit web app.

Upload an aircraft photo. A trained YOLOv11 detector draws boxes on the
visible damage; Google Gemini reads the photo and those detections and
writes a maintenance advisory.

Run with:  streamlit run app.py
"""

import os

import streamlit as st
from dotenv import load_dotenv
from google.genai import errors as genai_errors

from analyzer import SUPPORTED_MEDIA_TYPES, InspectionResult, analyze_image
from detector import DetectionResult, detect_damage

load_dotenv()

st.set_page_config(
    page_title="Aircraft Damage Inspector",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal custom styling so severities read clearly without depending on
# Streamlit's default theme.
st.markdown(
    """
    <style>
      .badge {
        display: inline-block;
        padding: 0.2rem 0.7rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-right: 0.4rem;
      }
      .sev-none, .sev-minor { background:#e8f5e9; color:#1b5e20; }
      .sev-moderate { background:#fff8e1; color:#bf6500; }
      .sev-severe   { background:#ffe0b2; color:#b71c1c; }
      .sev-critical { background:#ffebee; color:#880e4f; border:1px solid #b71c1c; }
      .conf-low    { background:#eceff1; color:#37474f; }
      .conf-medium { background:#e3f2fd; color:#0d47a1; }
      .conf-high   { background:#e8eaf6; color:#1a237e; }
      hr { margin: 1.2rem 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

SEVERITY_RANK = {"none": 0, "minor": 1, "moderate": 2, "severe": 3, "critical": 4}


def _badge(text: str, css_class: str) -> str:
    return f'<span class="badge {css_class}">{text}</span>'


def render_sidebar() -> float:
    """Sidebar with project context and the one user control (confidence)."""
    with st.sidebar:
        st.markdown("## How it works")
        st.markdown(
            "1. A **YOLOv11 detector** trained on 7,462 aircraft damage images "
            "scans the photo and draws boxes around damage it recognizes.\n\n"
            "2. **Google Gemini** then reads the photo plus the detector's "
            "findings and writes a maintenance advisory."
        )

        st.markdown("---")
        st.markdown("### Detector classes")
        st.markdown(
            "- Crack\n- Dent\n- Missing fastener\n- Paint off\n- Scratch"
        )

        st.markdown("---")
        st.markdown("### Settings")
        confidence = st.slider(
            "Detector confidence threshold",
            min_value=0.05,
            max_value=0.90,
            value=0.25,
            step=0.05,
            help="Lower = more boxes, but more false positives.",
        )

        st.markdown("---")
        st.caption(
            "Assistive triage tool only — not a substitute for a certified "
            "aircraft inspection."
        )

    return confidence


def render_metrics(detection: DetectionResult, result: InspectionResult) -> None:
    """Three big-number stats summarizing the analysis."""
    if result.damages:
        max_sev = max(
            (d.severity.value for d in result.damages),
            key=lambda s: SEVERITY_RANK[s],
        ).title()
    else:
        max_sev = "None"

    cols = st.columns(3)
    cols[0].metric("Damages identified", len(result.damages))
    cols[1].metric("Worst severity", max_sev)
    cols[2].metric("Detector boxes drawn", len(detection.detections))


def render_advisory(result: InspectionResult) -> None:
    """Render Gemini's structured advisory: assessment + per-damage cards."""
    if not result.aircraft_visible:
        st.warning(
            "This doesn't look like an aircraft. Please upload an aircraft photo."
        )
        return

    st.markdown("#### Overall assessment")
    st.write(result.overall_assessment)

    if not result.damage_present or not result.damages:
        st.success("No visible damage was identified.")
        return

    st.markdown("#### Per-damage findings")
    for i, item in enumerate(result.damages, start=1):
        sev_badge = _badge(item.severity.value.title(), f"sev-{item.severity.value}")
        conf_badge = _badge(
            f"Confidence: {item.confidence.value}",
            f"conf-{item.confidence.value}",
        )
        with st.expander(
            f"{i}. {item.damage_type} — {item.location}", expanded=True
        ):
            st.markdown(f"{sev_badge}{conf_badge}", unsafe_allow_html=True)
            st.markdown(f"**Observation:** {item.description}")
            st.markdown(f"**Recommended action:** {item.recommended_action}")


def render_detection_details(detection: DetectionResult) -> None:
    """Collapsed list of raw YOLO detections for the curious."""
    if not detection.detections:
        st.info(
            "The detector recognised none of its trained damage classes here. "
            "Gemini still inspected the photo for anything outside that vocabulary."
        )
        return

    with st.expander(
        f"Show raw detector output ({len(detection.detections)} box(es))"
    ):
        for i, d in enumerate(detection.detections, start=1):
            st.markdown(
                f"**{i}.** `{d.damage_class}`  —  "
                f"model confidence {d.confidence:.0%}  —  "
                f"bounding box {d.bbox}"
            )


def main() -> None:
    confidence = render_sidebar()

    st.title("✈️ Aircraft Damage Inspector")
    st.caption(
        "Hybrid AI pipeline: a fine-tuned YOLOv11 detector locates damage; "
        "Google Gemini interprets the scene and writes the maintenance advisory."
    )

    if not os.environ.get("GOOGLE_API_KEY"):
        st.error(
            "No `GOOGLE_API_KEY` found. Copy `.env.example` to `.env`, add "
            "your key, then restart the app."
        )
        st.stop()

    uploaded = st.file_uploader(
        "Upload an aircraft photo",
        type=["jpg", "jpeg", "png", "webp"],
        help="JPEG, PNG, or WebP.",
    )

    if uploaded is None:
        st.info("Choose a file above to begin.")
        return

    if uploaded.type not in SUPPORTED_MEDIA_TYPES:
        st.error(f"Unsupported image type: {uploaded.type}")
        return

    image_bytes = uploaded.getvalue()

    if not st.button("Analyze for damage", type="primary", use_container_width=True):
        st.image(image_bytes, caption=uploaded.name, use_container_width=True)
        return

    # Detector first - fast, local.
    with st.spinner("Running damage detector..."):
        try:
            detection = detect_damage(image_bytes, confidence=confidence)
        except FileNotFoundError:
            st.error(
                "Trained model `best.pt` not found in the project folder. "
                "Train it via train_colab.ipynb and put best.pt next to app.py."
            )
            return
        except Exception as e:
            st.error(f"Detector failed: {e}")
            return

    # Advisory second - sends detections to Gemini.
    with st.spinner("Writing maintenance advisory..."):
        try:
            result = analyze_image(
                image_bytes,
                uploaded.type,
                detections=detection.detections,
            )
        except genai_errors.APIError as e:
            st.error(f"Gemini API error: {e}")
            return
        except (ValueError, RuntimeError) as e:
            st.error(str(e))
            return

    render_metrics(detection, result)
    st.markdown("---")

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("### Detection")
        st.image(
            detection.annotated_image_bytes,
            caption=f"{uploaded.name} — annotated with detected damage",
            use_container_width=True,
        )
        render_detection_details(detection)

    with right:
        st.markdown("### Advisory")
        render_advisory(result)


if __name__ == "__main__":
    main()
