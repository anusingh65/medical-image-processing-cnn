"""
Medical-style image analysis UI (educational demo).
Patient username + visit log (JSON). Not a real EHR.
"""

from __future__ import annotations

import base64
import hashlib
import html
import re
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageOps

from config import BODY_PARTS
from health_info import build_plain_summary, disease_catalog_markdown, render_education_sections
from inference import load_model, predict_image, preprocess_upload
from patient_records import (
    all_visits_chronological,
    append_visit,
    ensure_patient,
    list_visits,
    validate_username,
)
from report_export import build_html_report, build_pdf_report
from explainability import explain_and_overlay

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
REPORTS_DIR = Path(__file__).resolve().parent / "reports"

MODALITY_LABEL = {
    "Chest": "Chest radiograph (frontal)",
    "Brain": "Brain MRI (local folders: binary or multi-class)",
}

I18N = {
    "English": {
        "detected_disease": "Detected disease",
        "plain_language_result": "Plain-language result",
        "disease_types_route": "Disease types for this body route",
        "care_guidance": "Educational care guidance (non-diagnostic)",
        "confidence_chart": "Confidence chart (top predictions)",
        "download_reports": "Download report",
        "download_html": "Download HTML report",
        "download_pdf": "Download PDF report",
        "pdf_missing": "PDF export requires reportlab. Run: `python3 -m pip install -r requirements.txt`",
        "language": "Language",
    },
    "Hindi": {
        "detected_disease": "Pahchani gayi bimaari",
        "plain_language_result": "Saral bhaasha mein result",
        "disease_types_route": "Is body route ke disease types",
        "care_guidance": "Shiksha ke liye care guidance (diagnosis nahi)",
        "confidence_chart": "Confidence chart (top predictions)",
        "download_reports": "Report download karein",
        "download_html": "HTML report download",
        "download_pdf": "PDF report download",
        "pdf_missing": "PDF export ke liye reportlab chahiye. Chalayen: `python3 -m pip install -r requirements.txt`",
        "language": "Bhasha",
    },
}


def t(lang: str, key: str) -> str:
    return I18N.get(lang, I18N["English"]).get(key, key)


def _pattern_data_uri() -> str:
    p = ASSETS_DIR / "pattern_bg.svg"
    if not p.is_file():
        return ""
    return "data:image/svg+xml;base64," + base64.standard_b64encode(p.read_bytes()).decode("ascii")


def clinical_css(theme: str = "clinical") -> str:
    pat = _pattern_data_uri()
    pattern_block = ""
    if pat and theme == "clinical":
        pattern_block = f"""
    .stApp::before {{
        content: "";
        position: fixed;
        inset: 0;
        background-image: url("{pat}");
        background-repeat: repeat;
        pointer-events: none;
        z-index: 0;
    }}
    .main .block-container {{ position: relative; z-index: 1; }}
    """

    if theme == "dark":
        app_bg = "linear-gradient(165deg, #0c141c 0%, #121d28 40%, #182430 100%) !important;"
        main_text = """
    .main .block-container p, .main .block-container li, .main .block-container h1,
    .main .block-container h2, .main .block-container h3, .main .block-container h4 {
        color: #e6edf3 !important;
    }
    """
        dark_extra = """
    .meta-row { color: #b8d4e8 !important; background: rgba(25,40,55,0.92) !important; border-left-color: #3d9eff !important; }
    .report-title { color: #7dd3e8 !important; border-bottom-color: #3d9eff !important; }
    .finding-name { color: #d0e8f0 !important; }
    .finding-pct { color: #6ec8ff !important; }
    .footer-note { color: #9fb8c9 !important; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(180deg, #1a2836 0%, #141f2a 100%) !important;
        border: 1px solid #2a4a62 !important;
    }
    """
    else:
        app_bg = "linear-gradient(165deg, #c5e4ea 0%, #a8d4de 35%, #8ec9d4 100%) !important;"
        main_text = ""
        dark_extra = ""

    return f"""
<style>
    {pattern_block}
    .stApp {{
        background: {app_bg}
    }}
    {main_text}
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #042a35 0%, #063d4d 55%, #054a5c 100%) !important;
        border-right: 2px solid #0d7a8c !important;
    }}
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span:not([style]),
    section[data-testid="stSidebar"] label {{
        color: #d0eef3 !important;
    }}
    section[data-testid="stSidebar"] .stSelectbox label {{
        color: #e8fbff !important;
    }}
    section[data-testid="stSidebar"] h3 {{
        color: #7dd3e8 !important;
    }}
    .med-header {{
        background: linear-gradient(180deg, #063d52 0%, #042f3d 100%);
        color: #e8f8fa;
        padding: 1rem 1.25rem;
        border-radius: 6px;
        margin: -1rem -1rem 0.5rem -1rem;
        border-bottom: 3px solid #0d8fa8;
        box-shadow: 0 4px 14px rgba(5, 40, 50, 0.35);
    }}
    .med-header h1 {{
        font-size: 1.35rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        margin: 0 0 0.35rem 0;
        font-family: ui-sans-serif, system-ui, sans-serif;
    }}
    .med-badge {{
        display: inline-block;
        background: #c45c26;
        color: #fff;
        font-size: 0.7rem;
        font-weight: 700;
        padding: 0.2rem 0.5rem;
        border-radius: 2px;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }}
    .med-sub {{
        font-size: 0.8rem;
        color: #9fd4e0;
        margin-top: 0.35rem;
    }}
    .report-title {{
        color: #063d52;
        font-size: 0.95rem;
        font-weight: 700;
        border-bottom: 2px solid #0d8fa8;
        padding-bottom: 6px;
        margin-bottom: 12px;
    }}
    .meta-row {{
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.78rem;
        color: #0a4d5c;
        line-height: 1.6;
        background: rgba(232, 248, 250, 0.85);
        padding: 10px 14px;
        border-radius: 4px;
        border-left: 4px solid #0d8fa8;
    }}
    .finding-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 8px 0;
        border-bottom: 1px solid #b8dce6;
        font-size: 0.88rem;
    }}
    .finding-name {{ color: #063d52; max-width: 68%; }}
    .finding-pct {{
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        color: #0a7ea4;
        font-weight: 600;
    }}
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background: linear-gradient(180deg, #e8f6f9 0%, #d8eef4 100%) !important;
        border: 1px solid #6ec4d4 !important;
        border-radius: 8px !important;
        box-shadow: 0 2px 12px rgba(6, 61, 82, 0.12);
        padding: 8px 12px 16px 12px;
    }}
    .footer-note {{ color: #0a4d5c !important; }}
    {dark_extra}
</style>
"""


def clinical_preview(pil: Image.Image, body: str, invert_xray: bool) -> Image.Image:
    if body == "Chest":
        g = pil.convert("L")
        g = ImageOps.autocontrast(g, cutoff=0.5)
        if invert_xray:
            g = ImageOps.invert(g)
        return g.convert("RGB")
    if body == "Brain":
        g = pil.convert("L")
        g = ImageOps.autocontrast(g, cutoff=0.5)
        return g.convert("RGB")
    return pil


def pacs_frame_view(im: Image.Image, header: str = "PRIMARY VIEW") -> Image.Image:
    bg = (8, 32, 44)
    bar = (14, 58, 72)
    margin = 14
    bar_h = 26
    target_min = 420
    w, h = im.size
    scale = max(target_min / max(w, h, 1), 1.0)
    scale = min(scale, 2.5)
    if scale > 1.001:
        im = im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        w, h = im.size

    out_w = w + 2 * margin
    out_h = h + 2 * margin + bar_h
    canvas = Image.new("RGB", (out_w, out_h), bg)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, out_w, bar_h], fill=bar)
    draw.text((10, 6), header, fill=(180, 230, 240))
    canvas.paste(im, (margin, bar_h + margin))
    return canvas


def render_header(theme: str = "clinical") -> None:
    st.markdown(clinical_css(theme), unsafe_allow_html=True)
    st.markdown(
        """
<div class="med-header">
  <span class="med-badge">Educational demo — not for diagnosis</span>
  <h1>Image analysis workstation</h1>
  <div class="med-sub">Patient username · visit log · CNN read (MedMNIST)</div>
</div>
""",
        unsafe_allow_html=True,
    )


st.set_page_config(
    page_title="Image Analysis Workstation",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "patient_username_input" not in st.session_state:
    st.session_state.patient_username_input = ""
if "upload_hash" not in st.session_state:
    st.session_state.upload_hash = None
if "study_id_session" not in st.session_state:
    st.session_state.study_id_session = None
if "saved_visit_keys" not in st.session_state:
    st.session_state.saved_visit_keys = set()
if "app_theme_radio" not in st.session_state:
    st.session_state.app_theme_radio = "Clinical"


def active_patient_username() -> tuple[bool, str]:
    """Valid username from the sidebar field — no extra button required to save."""
    raw = (st.session_state.get("patient_username_input") or "").strip()
    if not raw:
        return False, ""
    return validate_username(raw)


with st.sidebar:
    sb = ASSETS_DIR / "sidebar_medical.svg"
    if sb.is_file():
        st.image(str(sb), use_container_width=True)

    st.radio(
        "Appearance",
        ["Clinical", "Dark"],
        horizontal=True,
        key="app_theme_radio",
        help="Clinical = teal theme. Dark = low-light main panel.",
    )
    ui_theme = "dark" if st.session_state.app_theme_radio == "Dark" else "clinical"
    lang = st.selectbox(I18N["English"]["language"], ["English", "Hindi"], index=0)

    st.markdown("### Patient")
    st.text_input(
        "Patient username",
        key="patient_username_input",
        placeholder="e.g. JD_001",
        help="Visits save to data/patient_records.json when this is filled (valid format). "
        "You do not need to click Register to save — Register only creates the folder entry.",
    )
    if st.button("Register / load patient"):
        ok, msg = validate_username(st.session_state.get("patient_username_input", ""))
        if ok:
            ensure_patient(msg)
            st.success(f"Patient record ready: **{msg}**")
        else:
            st.warning(msg)
    ok_p, uname = active_patient_username()
    if ok_p:
        st.caption(f"Saving visits as: **{uname}**")
        visits_side = list_visits(uname, 8)
        if visits_side:
            with st.expander("Recent visits (this device)", expanded=True):
                for v in visits_side:
                    ps = v.get("plain_summary", "") or ""
                    head = f"{v['time'][:19]} · {v['body_part']} · {v['study_id']}"
                    if len(ps) > 80:
                        st.caption(f"{head}\n_{ps[:80]}…_")
                    else:
                        st.caption(f"{head}\n{ps}" if ps else head)
        else:
            st.caption("_No visits stored yet for this username._")
    else:
        st.caption("Enter a valid username to **save** visits and see history.")

    st.markdown("---")
    st.markdown("### Acquisition")
    body = st.selectbox("Anatomical / modality route", ["Chest", "Brain"])
    st.caption(MODALITY_LABEL[body])
    st.markdown("---")
    invert_xray = False
    if body == "Chest":
        invert_xray = st.checkbox(
            "Radiograph-style display (invert grayscale)",
            value=True,
            help="Display only.",
        )
    uploaded = st.file_uploader(
        "Import image (PNG / JPG / WEBP)",
        type=["png", "jpg", "jpeg", "webp"],
    )
    show_arrows = st.checkbox(
        "Show disease arrows (Grad-CAM)",
        value=True,
        help="Educational visualization only (not clinical interpretation).",
    )
    max_labels = 14 if body == "Chest" else 2
    top_k_mark = st.slider(
        "Number of top labels to mark",
        1,
        max_labels,
        max_labels,
        help="For Chest, this can be up to 14 labels; for Brain, up to 2 labels.",
    )
    st.markdown("---")
    with st.expander("Limitations", expanded=False):
        st.markdown(
            """
- **Not for clinical use.**
- **No cures or prescriptions** — see “Health information” for general education only.
- Models use **28×28** inputs (demo).
            """
        )
    with st.expander("Evaluation & plots (offline)", expanded=False):
        st.markdown(
            "Run on your machine (not in browser):\n\n"
            "`python3 evaluate.py --all` → `reports/metrics_*.txt` + confusion PNGs\n\n"
            "`python3 plot_training.py --all` → training curves from `checkpoints/logs/`"
        )
        for p in sorted(REPORTS_DIR.glob("metrics_*.txt")):
            st.caption(f"Found: `{p.name}`")

render_header(ui_theme)

bn = ASSETS_DIR / "banner_medical.svg"
if bn.is_file():
    st.image(str(bn), use_container_width=True)

now = datetime.now().strftime("%Y-%m-%d %H:%M")

if uploaded is None:
    st.info(
        "Set a **patient username** in the sidebar, choose a **route**, and **import an image** to run analysis."
    )
    ok_hist, uname_hist = active_patient_username()
    if ok_hist:
        st.markdown("### Patient visit history")
        hist0 = all_visits_chronological(uname_hist)
        if hist0:
            table_rows0 = [
                {
                    "Time": (v.get("time") or "")[:19].replace("T", " "),
                    "Study ID": v.get("study_id", ""),
                    "Route": v.get("body_part", ""),
                    "Summary (demo)": (v.get("plain_summary") or "")[:140]
                    + ("…" if len(v.get("plain_summary") or "") > 140 else ""),
                }
                for v in hist0
            ]
            st.dataframe(table_rows0, use_container_width=True, hide_index=True)
            st.caption(f"Total visits for **{uname_hist}**: {len(hist0)} · file: `data/patient_records.json`")
        else:
            st.caption(f"No visits stored yet for **{uname_hist}**.")
    st.stop()

# Stable study ID per upload (avoids duplicate rows on Streamlit reruns)
file_hash = hashlib.sha256(uploaded.getvalue()).hexdigest()[:20]
if st.session_state.upload_hash != file_hash:
    st.session_state.upload_hash = file_hash
    st.session_state.study_id_session = str(uuid.uuid4())[:8].upper()
study_id = st.session_state.study_id_session

pil_raw = Image.open(uploaded).convert("RGB")
gray = np.asarray(pil_raw.convert("L"))
if float(gray.std()) < 4.0:
    st.warning("**Low contrast** — the image looks mostly flat. Demo scores may be unreliable.")
if min(pil_raw.size) < 48:
    st.warning("**Very small image** — resolution is limited; the model still downsamples to 28×28.")

display_img = clinical_preview(pil_raw, body, invert_xray)
framed = pacs_frame_view(display_img)

patient_line = ""
_okp, _uname = active_patient_username()
if _okp:
    patient_line = f"<strong>Patient</strong> {html.escape(_uname)} &nbsp;·&nbsp; "

st.markdown(
    f'<p class="meta-row">{patient_line}'
    f"<strong>Study ref</strong> {study_id} &nbsp;·&nbsp; "
    f"<strong>Received</strong> {now} &nbsp;·&nbsp; "
    f"<strong>Route</strong> {html.escape(body)} ({html.escape(MODALITY_LABEL[body])})</p>",
    unsafe_allow_html=True,
)

left, right = st.columns([1.2, 1.0])

with left:
    viewer_slot = st.empty()
    viewer_slot.image(framed, use_container_width=True)
    st.caption("Viewer preview (scaled). Model input is resized to 28×28 (or 28³) for inference.")

with right:
    try:
        report = st.container(border=True)
    except TypeError:
        report = st.container()
    with report:
        st.markdown(
            f'<div class="report-title">{html.escape(t(lang, "detected_disease"))}</div>',
            unsafe_allow_html=True,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            model, ckpt = load_model(body, device)
            batch = preprocess_upload(pil_raw, body)
            result = predict_image(model, batch, ckpt, device)
        except FileNotFoundError as e:
            st.error(str(e))
            st.info(
                f"Train this route first, e.g. `python3 train.py --body {body} --epochs "
                f"{3 if body=='Chest' else 10} --subset 10000`"
            )
            st.stop()

        # Show only the final decision line(s) (minimal output)
        name, p = result["predictions"][0]
        st.markdown(f"**{html.escape(name)}** ({p*100:.1f}%)")

        # Optional Grad-CAM arrow overlay on the uploaded image
        if show_arrows:
            # Use all_predictions sorted by probability so arrows mark the most likely labels
            # (even when the on-screen predictions list uses thresholding).
            all_pairs = result.get("all_predictions", [])
            if not all_pairs:
                all_pairs = result.get("predictions", [])
            all_pairs_sorted = sorted(all_pairs, key=lambda x: float(x[1]), reverse=True)
            pred_pairs = all_pairs_sorted[:top_k_mark]
            label_names = ckpt.get("label_names", [])
            name_to_idx = {n: i for i, n in enumerate(label_names)}
            target_indices = [name_to_idx[n] for n, _p in pred_pairs if n in name_to_idx]
            if target_indices:
                colors = [
                    (255, 60, 120),    # pink/red
                    (0, 190, 255),     # cyan
                    (0, 210, 140),    # green
                    (255, 210, 0),     # yellow
                    (180, 90, 255),    # purple
                    (255, 120, 0),     # orange
                    (0, 140, 255),     # blue
                    (140, 255, 0),     # lime
                    (255, 0, 80),      # magenta
                    (0, 255, 200),    # teal
                    (120, 80, 255),    # indigo
                    (255, 80, 160),    # rose
                    (80, 200, 255),    # sky
                    (200, 120, 255),   # violet
                ]
                explained = explain_and_overlay(
                    model=model,
                    ckpt=ckpt,
                    body_part=body,
                    input_tensor=batch,
                    display_pil=display_img,
                    target_indices=target_indices,
                    colors=colors,
                )
                explained_framed = pacs_frame_view(explained)
                viewer_slot.image(
                    explained_framed,
                    use_container_width=True,
                )
                st.caption("Grad-CAM arrows highlight demo model attention regions (visualization only).")

plain_md, edu_keys = build_plain_summary(body, result)
edu_md = render_education_sections(edu_keys)

st.markdown("---")
st.markdown(f"### {t(lang, 'plain_language_result')}")
st.markdown(plain_md)

disease_info_md = disease_catalog_markdown(body)
with st.expander(t(lang, "disease_types_route"), expanded=False):
    st.markdown(disease_info_md)

with st.expander(t(lang, "care_guidance"), expanded=False):
    st.markdown(edu_md if edu_md else "_No education notes available._")

st.markdown(f"### {t(lang, 'confidence_chart')}")
chart_pairs = result.get("all_predictions", result.get("predictions", []))
chart_pairs = sorted(chart_pairs, key=lambda x: float(x[1]), reverse=True)[:8]
if chart_pairs:
    df_chart = pd.DataFrame(chart_pairs, columns=["label", "confidence"])
    st.bar_chart(df_chart.set_index("label"))

st.markdown(f"### {t(lang, 'download_reports')}")
disclaimer_text = (
    "Non-diagnostic demonstration. Do not use for treatment decisions."
)
patient_for_report = _uname if _okp else ""
html_report = build_html_report(
    patient=patient_for_report,
    study_id=study_id,
    body_part=body,
    modality=MODALITY_LABEL[body],
    plain_summary_md=plain_md,
    predictions=result.get("predictions", []),
    disclaimer=disclaimer_text,
)
st.download_button(
    label=t(lang, "download_html"),
    data=html_report,
    file_name=f"report_{body.lower()}_{study_id}.html",
    mime="text/html",
)
try:
    pdf_report = build_pdf_report(
        patient=patient_for_report,
        study_id=study_id,
        body_part=body,
        modality=MODALITY_LABEL[body],
        plain_summary_md=plain_md,
        predictions=result.get("predictions", []),
        disease_info_md=disease_info_md,
        guidance_md=edu_md,
        disclaimer=disclaimer_text,
    )
    st.download_button(
        label=t(lang, "download_pdf"),
        data=pdf_report,
        file_name=f"report_{body.lower()}_{study_id}.pdf",
        mime="application/pdf",
    )
except RuntimeError:
    st.info(t(lang, "pdf_missing"))

# Save visit once per (patient, study, body) — avoids duplicates on widget reruns
ok_save, uname_save = active_patient_username()
if ok_save:
    save_key = f"{uname_save}|{study_id}|{body}"
    if save_key not in st.session_state.saved_visit_keys:
        snapshot = [
            {"name": n, "probability": round(float(p), 5)}
            for n, p in result["predictions"][:8]
        ]
        plain_store = re.sub(r"\*\*", "", plain_md)
        try:
            ensure_patient(uname_save)
            append_visit(
                uname_save,
                study_id=study_id,
                body_part=body,
                plain_summary=plain_store[:500],
                predictions_snapshot=snapshot,
            )
            st.session_state.saved_visit_keys.add(save_key)
            st.success(
                f"Visit saved for **{uname_save}** → `data/patient_records.json` on this computer."
            )
        except OSError as e:
            st.error(f"Could not write patient file: {e}")
    else:
        st.caption(f"Visit already logged for **{uname_save}** · study **{study_id}**.")
else:
    st.caption(
        "Enter a **patient username** in the sidebar (e.g. `JD_001`) to save this visit to history."
    )

# Full history table for active patient (reads fresh from disk after save)
if ok_save:
    st.markdown("---")
    st.markdown("### Patient visit history")
    hist = all_visits_chronological(uname_save)
    if hist:
        table_rows = [
            {
                "Time": (v.get("time") or "")[:19].replace("T", " "),
                "Study ID": v.get("study_id", ""),
                "Route": v.get("body_part", ""),
                "Summary (demo)": (v.get("plain_summary") or "")[:140]
                + ("…" if len(v.get("plain_summary") or "") > 140 else ""),
            }
            for v in hist
        ]
        st.dataframe(table_rows, use_container_width=True, hide_index=True)
        st.caption(f"Total visits stored for **{uname_save}**: {len(hist)}")
    else:
        st.info("No visits in file yet — complete an analysis with this username to add one.")

st.markdown(
    """
---
<p class="footer-note" style="font-size:0.85rem;">

<strong>Non-diagnostic demonstration.</strong> Patient records are stored locally in <code>data/patient_records.json</code> for coursework only—not a legal medical record.

</p>
""",
    unsafe_allow_html=True,
)
