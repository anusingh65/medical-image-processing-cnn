# Medical image CNN demo (body-part routing)

Small **minor project**: train convolutional networks on [MedMNIST](https://medmnist.com/) benchmarks, then run a **Streamlit** app where you pick a body region (**Chest**, **Brain**), upload an image, and see predicted labels.

## What each region uses

| Region | Dataset | Task |
|--------|---------|------|
| Chest | PneumoniaMNIST | Normal vs Pneumonia (**binary**) |
| Brain | Local folder (`data/brain_tumor/`) | **Binary** (e.g. yes/no) or **multi-class** (one folder per class, e.g. glioma/meningioma/pituitary/no_tumor) |

**Note:** Brain uses **2D slices** in standard image folders. Class names are the **subfolder names** under `train/`.

## Setup

```bash
cd "/path/to/Medical Image Processing"
python3 -m pip install -r requirements.txt
```

## Data files

MedMNIST stores `.npz` files under `~/.medmnist/`.

### If `train.py` fails with `SSL: CERTIFICATE_VERIFY_FAILED` (common on macOS)

Python’s downloader cannot verify HTTPS certificates until you fix the system store (e.g. run **Install Certificates.command** next to the Python 3.13 installer). **Easiest workaround:** download the same files with `curl` using the helper script:

```bash
python3 download_data.py --body Chest
# or everything at once (large download):
python3 download_data.py --all
```

Then run `train.py` again; it will see the files and skip the broken Python download.

Alternatively, download manually from the [Zenodo record](https://zenodo.org/records/10519652) into `~/.medmnist/` (e.g. `pneumoniamnist.npz`).

Training only triggers a Python download when the matching file is **missing**.

## Train checkpoints

```bash
# Train with effective sample count per epoch (10000 means repeats if dataset is smaller)
python3 train.py --body Chest --epochs 3 --subset 10000
python3 train.py --body Brain --epochs 10 --subset 10000
```

## Brain MRI dataset (local)

Put images in **one subfolder per class**. Examples:

**Binary**

```
data/brain_tumor/train/yes/
data/brain_tumor/train/no/
```

**Multi-class** (e.g. common public MRI slice datasets)

```
data/brain_tumor/train/glioma/
data/brain_tumor/train/meningioma/
data/brain_tumor/train/pituitary/
data/brain_tumor/train/no_tumor/
```

Optional: `val/<class>/`, `test/<class>/`. If you only have flat folders `data/brain_tumor/<class>/`, the code auto-splits deterministically.

### Recommended dataset prep flow

1) Put raw images in one folder per class, for example:

```
data/brain_tumor/raw/glioma/
data/brain_tumor/raw/meningioma/
data/brain_tumor/raw/pituitary/
data/brain_tumor/raw/no_tumor/
```

(Binary is still supported: `raw/yes/`, `raw/no/`.)

2) Build train/val/test splits automatically:

```bash
python3 prepare_brain_dataset.py --min-per-class 10
```

3) Train (re-train after you change the number of classes so `brain_tumor.pt` matches):

```bash
python3 train.py --body Brain --epochs 15 --subset 10000
```

Weights are saved under `checkpoints/`. Each run also writes **`checkpoints/logs/<checkpoint>_history.csv`** (epoch, train_loss, val_loss) for plots.

## Test metrics & confusion matrices (optional)

After training, evaluate on the **held-out test split**:

```bash
python3 evaluate.py --body Chest
python3 evaluate.py --body Brain
python3 evaluate.py --all
```

Outputs:

- `reports/metrics_chest.txt` — **ACC** and **AUC** on PneumoniaMNIST test (via MedMNIST `Evaluator`).
- `reports/metrics_brain.txt` — **ACC** and **macro AUC (one-vs-rest)** on your local `test/` split; `classes=` lists folder names.
- `reports/confusion_chest.png`, `reports/confusion_brain.png`
- **`reports/teacher_metrics_summary.txt`** — combined Chest + Brain numbers (written when you run `evaluate.py --all`), handy for coursework hand-in.

## Training curves (plots)

```bash
python3 plot_training.py --body Chest
python3 plot_training.py --body Brain
python3 plot_training.py --all
```

Reads `checkpoints/logs/*_history.csv` and saves PNGs under `reports/`.

## App extras

- **Appearance:** Clinical (teal) or **Dark** theme in the sidebar.
- **Image checks:** warns on very low contrast or tiny uploads.
- **HTML export:** download a simple coursework report after analysis.
- **Patient visits:** stored in `data/patient_records.json` (see main app).

## Docker (optional)

```bash
docker build -t medimg-demo .
docker run -p 8501:8501 -v ~/.medmnist:/root/.medmnist medimg-demo
```

Mount checkpoints if you build the image without `.pt` files (see `.dockerignore`).

## Run the web UI

```bash
python3 -m streamlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

## Disclaimer

Educational demo only — **not** for diagnosis or treatment. Models are trained on low-resolution benchmarks; real clinical images need proper validation, ethics approval, and regulatory review where applicable.
