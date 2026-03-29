"""Body-part routes: MedMNIST dataset key, checkpoint filename, and task type."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

# Maps UI body part -> MedMNIST dataset key, saved weights name, and multi-label flag
BODY_PARTS = {
    "Chest": {
        "dataset": "pneumoniamnist",
        "checkpoint": "chest_pneumoniamnist.pt",
        "multi_label": False,
        "description": "Chest X-ray: Normal vs Pneumonia (binary).",
    },
    "Brain": {
        "dataset": "brain_tumor_local",
        "checkpoint": "brain_tumor.pt",
        "multi_label": False,
        "description": "Brain MRI (local ImageFolder): binary (e.g. yes/no) or multi-class (folder per tumor type).",
    },
}
