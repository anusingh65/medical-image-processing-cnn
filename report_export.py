"""Build export reports (HTML/PDF) for the Streamlit demo."""

from __future__ import annotations

import html as html_mod
from datetime import datetime
from typing import Any


def build_html_report(
    *,
    patient: str,
    study_id: str,
    body_part: str,
    modality: str,
    plain_summary_md: str,
    predictions: list[tuple[str, float]],
    disclaimer: str,
) -> str:
    rows = "".join(
        f"<tr><td>{html_mod.escape(n)}</td><td>{p * 100:.2f}%</td></tr>"
        for n, p in predictions[:12]
    )
    ps = html_mod.escape(plain_summary_md.replace("**", ""))
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Demo report {html_mod.escape(study_id)}</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 720px; margin: 24px auto; color: #222; }}
h1 {{ font-size: 1.2rem; }}
table {{ border-collapse: collapse; width: 100%; margin: 16px 0; }}
th, td {{ border: 1px solid #ccc; padding: 8px; text-align: left; }}
th {{ background: #f0f4f8; }}
.small {{ color: #555; font-size: 0.85rem; }}
</style></head><body>
<h1>Educational demo — not for diagnosis</h1>
<p class="small">Generated {html_mod.escape(datetime.now().isoformat(timespec="seconds"))}</p>
<p><strong>Patient username</strong> {html_mod.escape(patient or "(none)")}<br>
<strong>Study ref</strong> {html_mod.escape(study_id)}<br>
<strong>Route</strong> {html_mod.escape(body_part)} — {html_mod.escape(modality)}</p>
<h2>Plain-language summary</h2>
<p>{ps}</p>
<h2>Model output (top scores)</h2>
<table><thead><tr><th>Label</th><th>Score</th></tr></thead><tbody>{rows}</tbody></table>
<p class="small">{html_mod.escape(disclaimer)}</p>
</body></html>"""


def _plain_lines(text: str) -> list[str]:
    """Very small markdown-to-plain cleanup for PDF output."""
    cleaned = (
        text.replace("**", "")
        .replace("`", "")
        .replace("#### ", "")
        .replace("### ", "")
        .replace("## ", "")
        .replace("# ", "")
    )
    out: list[str] = []
    for ln in cleaned.splitlines():
        s = ln.strip()
        if not s:
            out.append("")
            continue
        if s.startswith("- "):
            out.append(f"* {s[2:]}")
        else:
            out.append(s)
    return out


def build_pdf_report(
    *,
    patient: str,
    study_id: str,
    body_part: str,
    modality: str,
    plain_summary_md: str,
    predictions: list[tuple[str, float]],
    disease_info_md: str,
    guidance_md: str,
    disclaimer: str,
) -> bytes:
    """
    Build a lightweight PDF report.

    Requires reportlab (see requirements.txt). Raises RuntimeError if unavailable.
    """
    try:
        from io import BytesIO
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
    except Exception as e:  # pragma: no cover - dependency/runtime environment specific
        raise RuntimeError(
            "PDF export requires the `reportlab` package. Run: python3 -m pip install -r requirements.txt"
        ) from e

    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    page_w, page_h = A4

    y = page_h - 48
    x = 48
    line_h = 15

    def write_line(line: str, bold: bool = False) -> None:
        nonlocal y
        if y < 60:
            c.showPage()
            y = page_h - 48
        c.setFont("Helvetica-Bold" if bold else "Helvetica", 10)
        c.drawString(x, y, line[:140])
        y -= line_h

    write_line("Educational demo report - Not for diagnosis", bold=True)
    write_line(datetime.now().isoformat(timespec="seconds"))
    write_line("")
    write_line(f"Patient username: {patient or '(none)'}")
    write_line(f"Study ref: {study_id}")
    write_line(f"Route: {body_part} - {modality}")
    write_line("")
    write_line("Plain-language summary", bold=True)
    for ln in _plain_lines(plain_summary_md):
        write_line(ln)
    write_line("")
    write_line("Model output (top scores)", bold=True)
    for name, p in predictions[:12]:
        write_line(f"- {name}: {p * 100:.2f}%")
    write_line("")
    write_line("Disease information", bold=True)
    for ln in _plain_lines(disease_info_md):
        write_line(ln)
    write_line("")
    write_line("Educational care guidance", bold=True)
    for ln in _plain_lines(guidance_md):
        write_line(ln)
    write_line("")
    write_line(disclaimer)

    c.save()
    return buf.getvalue()
