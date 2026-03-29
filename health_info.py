"""
Plain-language summaries and educational blurbs for the demo UI.

NOT medical advice. No diagnoses, drugs, or dosing. Educational / coursework use only.
"""

from __future__ import annotations

from typing import Any

# Educational text keyed by topic (never prescribe treatment)
EDUCATION_TOPICS: dict[str, dict[str, str]] = {
    "pneumonia": {
        "title": "About pneumonia (general information)",
        "body": (
            "Pneumonia means infection or inflammation of the lungs. In real care, doctors combine "
            "history, examination, and often blood tests or other imaging—not a single tiny AI preview. "
            "**Seek urgent care** if you have severe shortness of breath, confusion, bluish lips, or "
            "persistent high fever. Treatment, if needed, is chosen by a licensed clinician."
        ),
    },
    "chest_general": {
        "title": "Chest imaging (general information)",
        "body": (
            "Chest X-rays help clinicians look for conditions such as pneumonia, fluid in lungs, and other "
            "patterns. This app is a low-resolution classroom demo and cannot replace a radiologist. "
            "If you have chest pain, trouble breathing, or new severe symptoms, **contact emergency services "
            "or a doctor** as appropriate."
        ),
    },
    "brain_tumor_general": {
        "title": "Brain MRI (general information)",
        "body": (
            "This route classifies **local folder classes** you trained on (binary or multi-class, e.g. tumor subtypes). "
            "Real brain MRI interpretation requires radiology review, clinical history, and often additional tests. "
            "**Neurological symptoms** (weakness, seizures, sudden severe headache, confusion, speech changes) "
            "require medical evaluation."
        ),
    },
    "brain_tumor_next_steps": {
        "title": "If a tumor-like pattern is suspected (education only)",
        "body": (
            "Common real-world care pathways may include specialist consultation (neurology/neurosurgery/oncology), "
            "confirmatory MRI protocols, pathology review when indicated, and individualized treatment planning. "
            "Treatment can involve surgery, radiotherapy, chemotherapy, targeted therapy, or monitoring depending on "
            "tumor type and patient factors. **Only licensed clinicians can decide treatment.**"
        ),
    },
    "chest_next_steps": {
        "title": "If pneumonia-like pattern is suspected (education only)",
        "body": (
            "Doctors usually confirm with history, examination, oxygen level, and sometimes blood tests or repeat imaging. "
            "Management depends on severity, age, comorbidities, and likely cause. This demo cannot determine cause or "
            "treatment. Worsening breathlessness, chest pain, confusion, or persistent high fever needs urgent care."
        ),
    },
    "when_to_seek_care": {
        "title": "When to seek professional care",
        "body": (
            "- **Emergency:** severe breathing difficulty, crushing chest pain, signs of stroke, major trauma, "
            "uncontrolled bleeding.\n"
            "- **Urgent:** worsening chest symptoms (e.g. fever with difficulty breathing) or worsening neurological "
            "symptoms (e.g. confusion, severe headache, weakness).\n"
            "- **Routine:** follow-up questions about imaging — book a licensed provider.\n\n"
            "**This website does not provide diagnosis, prescriptions, or cures.**"
        ),
    },
}


def _chest_plain_summary(result: dict[str, Any]) -> tuple[str, list[str]]:
    """Heuristic plain text for chest route."""
    all_p = result.get("all_predictions") or result.get("predictions", [])
    d = {name: float(p) for name, p in all_p}
    pneu = d.get("pneumonia", d.get("Pneumonia", 0.0))
    max_p = max(d.values()) if d else 0.0
    max_name = max(d, key=d.get) if d else ""

    edu: list[str] = ["chest_general", "when_to_seek_care"]
    if pneu >= 0.25:
        edu = ["pneumonia", "chest_next_steps", *edu]

    # No explicit "normal" class in ChestMNIST — heuristic "broadly low concern"
    if max_p < 0.18:
        text = (
            "**Plain summary (demo):** No finding crossed a high-confidence bar on this toy model. "
            "That does **not** mean “normal” on a real scan—only that the demo output is weak/unclear."
        )
        return text, edu

    if pneu >= 0.35 and max_name == "pneumonia":
        text = (
            "**Plain summary (demo):** The model’s top label is **pneumonia** ("
            f"~{pneu:.0%} estimated). This is **not** a diagnosis and must not guide care."
        )
        return text, edu

    if pneu >= 0.35 and pneu >= max_p * 0.9:
        text = (
            "**Plain summary (demo):** The model gives relatively high weight to patterns associated "
            f"with **pneumonia** (~{pneu:.0%} estimated). This is **not** a diagnosis."
        )
        return text, edu

    text = (
        f"**Plain summary (demo):** Highest-scoring label among the **2** classes is **{max_name}** "
        f"(~{max_p:.0%} estimated). Many conditions can overlap on X-rays; only a clinician can interpret."
    )
    return text, edu


def _brain_plain_summary(result: dict[str, Any]) -> tuple[str, list[str]]:
    preds = result.get("predictions") or []
    top = preds[0] if preds else ("unknown", 0.0)
    name, p = top[0], top[1]
    edu = ["brain_tumor_general", "when_to_seek_care"]
    neg = {"no", "notumor", "no_tumor", "healthy", "normal", "none"}
    if str(name).strip().lower() not in neg and p >= 0.45:
        edu.insert(1, "brain_tumor_next_steps")
    n_cls = len(preds)
    if n_cls and n_cls > 2:
        top3 = ", ".join(f"{n} (~{float(pr):.0%})" for n, pr in preds[:3])
        text = (
            f"**Plain summary (demo):** Multi-class top labels: {top3}. "
            "Highest class: "
            f"**{name}** (~{p:.0%}). Not a diagnosis."
        )
    else:
        text = (
            f"**Plain summary (demo):** Top brain-route label is **{name}** (~{p:.0%}). "
            "This is not a diagnosis; it is an educational model output only."
        )
    return text, edu


def build_plain_summary(body_part: str, result: dict[str, Any]) -> tuple[str, list[str]]:
    """Returns (markdown_plain_summary, education_topic_keys)."""
    if body_part == "Chest":
        return _chest_plain_summary(result)
    if body_part == "Brain":
        return _brain_plain_summary(result)
    return ("", ["when_to_seek_care"])


def render_education_sections(keys: list[str]) -> str:
    seen: set[str] = set()
    parts: list[str] = []
    for k in keys:
        if k in seen or k not in EDUCATION_TOPICS:
            continue
        seen.add(k)
        block = EDUCATION_TOPICS[k]
        parts.append(f"#### {block['title']}\n{block['body']}")
    return "\n\n".join(parts)


def disease_catalog_markdown(body_part: str) -> str:
    """Quick disease/type reference shown in UI."""
    if body_part == "Chest":
        return (
            "- **Possible classes in this route:** `normal`, `pneumonia`\n"
            "- **Real-world chest conditions doctors consider (broader than this model):** "
            "pneumonia, pleural effusion, pulmonary edema, COPD/asthma exacerbation, pneumothorax, heart failure patterns.\n"
            "- **This demo predicts only the trained classes.**"
        )
    if body_part == "Brain":
        return (
            "- **Classes in this route:** whatever folder names you used under `data/brain_tumor/train/` "
            "(binary **yes/no**, or multi-class e.g. **glioma / meningioma / pituitary / no_tumor**).\n"
            "- **Broader real-world categories (not all modeled here):** glioma vs meningioma vs pituitary adenoma, "
            "metastasis, stroke, hemorrhage, infection, demyelination.\n"
            "- **This demo predicts only the classes you trained on.**"
        )
    return "- No catalog available."
