#!/usr/bin/env python3
"""Build a 15-slide coursework PPTX for the Medical Image Processing project."""

from __future__ import annotations

import re
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt

PROJECT = Path(__file__).resolve().parent
REPORTS = PROJECT / "reports"


def _read_metrics(name: str) -> dict[str, str]:
    p = REPORTS / name
    out: dict[str, str] = {}
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _fmt_pct(acc: str) -> str:
    try:
        return f"{float(acc) * 100:.2f}%"
    except (ValueError, TypeError):
        return acc


def main() -> None:
    chest = _read_metrics("metrics_chest.txt")
    brain = _read_metrics("metrics_brain.txt")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    def title_slide(title: str, subtitle: str) -> None:
        layout = prs.slide_layouts[0]
        s = prs.slides.add_slide(layout)
        s.shapes.title.text = title
        if s.placeholders[1]:
            s.placeholders[1].text = subtitle

    def bullets(title: str, lines: list[str]) -> None:
        layout = prs.slide_layouts[1]
        s = prs.slides.add_slide(layout)
        s.shapes.title.text = title
        tf = s.placeholders[1].text_frame
        tf.clear()
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = line
            p.level = 0
            p.font.size = Pt(18)

    def two_col_title(title: str, left_title: str, left_lines: list[str], right_title: str, right_lines: list[str]) -> None:
        layout = prs.slide_layouts[5]  # blank
        s = prs.slides.add_slide(layout)
        tx = s.shapes.add_textbox(Inches(0.5), Inches(0.35), Inches(12), Inches(0.8))
        tx.text_frame.text = title
        tx.text_frame.paragraphs[0].font.size = Pt(28)
        tx.text_frame.paragraphs[0].font.bold = True

        lbox = s.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(5.8), Inches(5.8))
        ltf = lbox.text_frame
        ltf.text = left_title
        ltf.paragraphs[0].font.bold = True
        ltf.paragraphs[0].font.size = Pt(20)
        for ln in left_lines:
            p = ltf.add_paragraph()
            p.text = ln
            p.font.size = Pt(16)
            p.level = 0

        rbox = s.shapes.add_textbox(Inches(6.8), Inches(1.2), Inches(5.8), Inches(5.8))
        rtf = rbox.text_frame
        rtf.text = right_title
        rtf.paragraphs[0].font.bold = True
        rtf.paragraphs[0].font.size = Pt(20)
        for ln in right_lines:
            p = rtf.add_paragraph()
            p.text = ln
            p.font.size = Pt(16)

    def pic_slide(title: str, img_path: Path, caption: str) -> None:
        layout = prs.slide_layouts[5]
        s = prs.slides.add_slide(layout)
        t = s.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12), Inches(0.7))
        t.text_frame.text = title
        t.text_frame.paragraphs[0].font.size = Pt(26)
        t.text_frame.paragraphs[0].font.bold = True
        if img_path.is_file():
            s.shapes.add_picture(str(img_path), Inches(2.2), Inches(1.1), width=Inches(9))
        cap = s.shapes.add_textbox(Inches(0.8), Inches(6.5), Inches(11.5), Inches(0.9))
        cap.text_frame.text = caption
        cap.text_frame.paragraphs[0].font.size = Pt(14)

    chest_acc = chest.get("ACC", "—")
    chest_auc = chest.get("AUC", "—")
    brain_acc = brain.get("ACC", "—")
    brain_auc = brain.get("AUC", "—")
    n_test = brain.get("n_test", "—")
    n_cls = brain.get("n_classes", "—")
    classes = brain.get("classes", "—")

    # --- 15 slides ---
    title_slide(
        "Medical Image Processing — CNN Demo",
        "Body-region routing: Chest X-ray vs Brain MRI (educational project)\n"
        "PyTorch · MedMNIST · Streamlit",
    )

    bullets(
        "Objectives",
        [
            "Classify medical images by anatomical route (Chest / Brain).",
            "Chest: normal vs pneumonia (PneumoniaMNIST benchmark).",
            "Brain: multi-class local MRI-style slices (folder names = classes).",
            "Deliver a Streamlit UI with predictions, charts, and PDF/HTML export.",
        ],
    )

    bullets(
        "System overview",
        [
            "Training: train.py saves checkpoints under checkpoints/",
            "Inference + UI: Streamlit app (app.py) loads ResNet-18 weights.",
            "Evaluation: evaluate.py → ACC / AUC + confusion matrices in reports/",
            "Disclaimer: coursework demo — not for clinical diagnosis.",
        ],
    )

    two_col_title(
        "Datasets",
        "Chest — PneumoniaMNIST",
        [
            "Source: MedMNIST (.npz in ~/.medmnist/).",
            "Input: 28×28 grayscale chest X-ray.",
            "Task: binary — normal vs pneumonia.",
        ],
        "Brain — local folders",
        [
            "Path: data/brain_tumor/ with train/val/test per class.",
            "Input: 224×224 RGB (slice-style images).",
            "Multi-class: e.g. glioma, meningioma, pituitary, no_tumor.",
        ],
    )

    bullets(
        "Model architecture",
        [
            "Backbone: ResNet-18 (torchvision), adapted first conv for channel count.",
            "Chest: 1 channel (grayscale).",
            "Brain: 3 channels (RGB).",
            "Loss: CrossEntropyLoss (single-label for both routes in this project).",
        ],
    )

    bullets(
        "Training setup",
        [
            "Optimizer: Adam; device: CUDA / Apple MPS / CPU.",
            "Optional --subset to repeat samples when the dataset is small.",
            "Logs: checkpoints/logs/*_history.csv for learning curves.",
            "Brain demo data may be synthetic — metrics are for pipeline validation only.",
        ],
    )

    bullets(
        f"Chest — test metrics (PneumoniaMNIST)",
        [
            f"Accuracy (ACC): {_fmt_pct(chest_acc)}" if chest_acc != "—" else "Accuracy: (run evaluate.py)",
            f"Area under ROC (AUC): {chest_auc}" if chest_auc != "—" else "AUC: (run evaluate.py)",
            "Evaluated on the official test split (no train/test file overlap).",
        ],
    )

    pic_slide(
        "Chest — confusion matrix (test set)",
        REPORTS / "confusion_chest.png",
        "Rows = true label, columns = predicted label (argmax).",
    )

    bullets(
        f"Brain — test metrics (local split)",
        [
            f"Accuracy (ACC): {_fmt_pct(brain_acc)}" if brain_acc != "—" else "Accuracy: —",
            f"Macro AUC (one-vs-rest): {brain_auc}",
            f"Classes ({n_cls}): {classes}",
            f"Test size: n_test = {n_test}",
            "High scores on tiny or synthetic data are not clinical performance.",
        ],
    )

    pic_slide(
        "Brain — confusion matrix (local test)",
        REPORTS / "confusion_brain.png",
        f"Classes: {classes}. Interpret with small n_test cautiously.",
    )

    bullets(
        "Streamlit application",
        [
            "Upload PNG/JPG; choose Chest or Brain route.",
            "Top-k predictions + confidence bar chart.",
            "Educational disease notes + non-diagnostic care guidance.",
            "English / Hindi UI labels; HTML + PDF report download.",
            "Optional Grad-CAM style overlay (visualization only).",
        ],
    )

    bullets(
        "Data leakage — assessment",
        [
            "Chest: training uses train split; evaluation uses official test — no intended leakage.",
            "Brain: prepare_brain_dataset copies each image to only one of train/val/test.",
            "Real-world caveat: same patient appearing in train and test is not tracked here.",
            "Synthetic demo images are easy to separate — not leakage, but inflated metrics.",
        ],
    )

    bullets(
        "Limitations",
        [
            "Low-resolution chest input (28×28) for benchmark compatibility.",
            "Brain route uses 2D slices; real radiology is 3D + clinical context.",
            "Models are not validated for real clinical deployment.",
        ],
    )

    bullets(
        "Results summary",
        [
            f"Chest: ACC ≈ {_fmt_pct(chest_acc)}, AUC ≈ {chest_auc}" if chest.get("ACC") else "Chest: run evaluate.py",
            f"Brain: ACC ≈ {_fmt_pct(brain_acc)}, macro AUC ≈ {brain_auc}, n_test = {n_test}",
            "Full text: reports/teacher_metrics_summary.txt",
        ],
    )

    bullets(
        "Conclusion & future work",
        [
            "End-to-end pipeline: data → train → evaluate → interactive app.",
            "Next: larger real dataset, patient-level splits, stronger backbones.",
            "Thank you — questions?",
        ],
    )

    out = PROJECT / "Medical_Image_Processing_Project_15slides.pptx"
    prs.save(str(out))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
