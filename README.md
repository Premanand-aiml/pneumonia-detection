<div align="center">

# 🔬 Pneumonia Detection — DenseNet-121 Chest X-Ray Research Prototype

**15-label chest X-ray research prototype with Grad-CAM attention maps**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://pneumonia-detection-8l1f.onrender.com)
[![Paper](https://img.shields.io/badge/Paper-IRJMETS%202026-blue?style=for-the-badge)](https://www.irjmets.com/paperdetail.php?paperId=beae9a5e7e0e51ba28a5889f383afa76)
[![CI](https://github.com/Premanand-aiml/pneumonia-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Premanand-aiml/pneumonia-detection/actions/workflows/ci.yml)

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-DenseNet--121-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React%2019-Vite-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

</div>

---

## Overview

A full-stack **research prototype** that analyses chest radiographs and returns a **15-label score panel** with **Grad-CAM attention maps**.

- **Model:** fine-tuned **DenseNet-121** (15-output multi-label head, 224×224 input)
- **Sensitivity:** **94.75%** on 3,000 held-out images, *as reported in the co-authored paper* (see [Model performance](#model-performance) for threshold context)
- **Explainability:** Grad-CAM heatmaps over the image
- **Inputs:** DICOM (`.dcm`, `.dicom`), PNG, JPG
- **Outputs:** per-label sigmoid scores, a heuristic probability band, Grad-CAM overlay, downloadable PDF summary
- **UI:** dark-mode React dashboard with single-image and batch (10-image) analysis

> ⚠️ **Research prototype — not a medical device and not clinically validated.** Predictions are statistical model outputs, not diagnoses, and must not be used for clinical decisions.

> ℹ️ **Live demo:** hosted on Render's free tier (`ENABLE_CLIP=false`), so the first request after inactivity can take up to ~1 minute to wake.

---

## Screenshots

| Home | 15-Label Panel |
|:---:|:---:|
| ![Home](docs/screenshots/01-home.png) | ![15 diseases](docs/screenshots/02-diseases.png) |

| Batch Scoring | Detailed Analysis + Grad-CAM |
|:---:|:---:|
| ![Batch analysis](docs/screenshots/03-fast-analysis.png) | ![Detailed analysis](docs/screenshots/04-detailed-analysis.png) |

---

## Architecture

```mermaid
flowchart LR
    A["React UI<br/>Vite + Tailwind"] -->|"multipart/form-data"| B["FastAPI<br/>/predict_dicom"]
    B --> C{"Input validation<br/>(optional CLIP)"}
    C -->|reject| R["Rejection response<br/>with guidance"]
    C -->|accept| D["DenseNet-121<br/>15-label head"]
    D --> E["Grad-CAM<br/>heatmap"]
    E --> F["JSON + base64 heatmap"]
    F --> A
```

The FastAPI service also serves the compiled React bundle, so **one container = complete app**.

| Layer | Technology |
|---|---|
| Frontend | React 19, Vite, Tailwind CSS, html2canvas + jsPDF |
| Backend | FastAPI, Uvicorn, Pydantic |
| Model | PyTorch, torchvision, DenseNet-121 |
| Explainability | Grad-CAM (custom hook-based implementation) |
| Medical I/O | pydicom, Pillow, OpenCV |
| Optional validator | OpenCLIP ViT-B/32 (`ENABLE_CLIP=true`) |
| Deployment | Docker, Render |

---

## Model performance

The headline metrics below are **as reported in the co-authored IRJMETS paper (April 2026)**, evaluated by the authors on 3,000 held-out images. They have **not been independently reproduced** by the evaluation artifacts committed to this repository.

| Metric | Paper-reported value |
|---|---:|
| Sensitivity (recall) | **94.75%** |
| Specificity | **83.11%** |
| Precision | **74.52%** |
| F1-score | **0.8343** |
| AUC-ROC | **0.9235** |
| Accuracy | **87.10%** |
| Inference latency (GPU, paper) | **452 ms / image**; 10 images in 1.85 s |

**Threshold context.** The paper's threshold analysis reports two operating points on the pneumonia head:

| Pneumonia threshold | Sensitivity | Specificity | Precision | F1 |
|---:|---:|---:|---:|---:|
| 0.15 | 96.89% | 76.45% | 70.34% | 0.816 |
| 0.30 | 94.75% | 83.11% | 74.52% | 0.834 |

The paper selected 0.15 to favour recall. The live app also defaults to `PNEUMONIA_THRESHOLD=0.15` and uses heuristic probability bands (not clinical staging) for display. At startup the app logs the project's earlier training-report figures (**96.67% recall / 81.78% precision / 1.2 s latency**); those are project-reported numbers, separate from the paper's held-out results.

**About the committed evaluation files.** The JSON files under `clinical_core/evaluation_results/` are intermediate threshold-0.5 development runs (several classes have zero recall), and `clinical_core/models/combined_test_results_20260404_000607.json` / `threshold_optimization.json` cover a 624-image subset. They are development artifacts, **not** the paper's final validation, and should not be cited as such.

### The 15 output labels

`Pneumonia/Infiltrate` · `Aortic enlargement` · `Cardiomegaly` · `Cardiomediastinal Border` · `SubQ emphysema` · `Fracture` · `Tuberculosis` · `Hiatal Hernia` · `ILD` · `Pneumothorax` · `Pleural Effusion` · `Atelectasis` · `No Finding` · `Other lesion` · `Mediastinal Shift`

---

## Dataset

| Dataset | Images | Role |
|---|---:|---|
| [VinBigData Chest X-ray Abnormalities](https://www.kaggle.com/c/vinbigdata-chest-xray-abnormalities-detection) | 15,000 | Multi-label radiographic findings |
| [Chest X-Ray Images (Pneumonia) — Paul Mooney](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) | 5,216 | Pneumonia vs. normal supervision |
| **Combined training set** | **20,216** | Shared 15-position label vectors |
| Held-out evaluation (paper-reported) | 3,000 | Not used during training |

**Raw data is not redistributed in this repository.** Download the datasets from Kaggle and place them under `clinical_core/data/` following [`docs/DATASET.md`](docs/DATASET.md). That document also records the label-mapping constraints between the two sources — worth reading before retraining.

---

## Quick start

### Option 1 — Docker (recommended)

```bash
git clone https://github.com/Premanand-aiml/pneumonia-detection.git
cd pneumonia-detection/clinical_core
docker build -t pneumonia-ai .
docker run -p 8080:8080 pneumonia-ai
```

Open **http://localhost:8080**.

### Option 2 — Run locally

```bash
# Backend
python -m venv .venv
# Windows: .venv\Scripts\activate    |  macOS/Linux: source .venv/bin/activate
pip install -r clinical_core/requirements.txt

cd clinical_core
uvicorn api.main:app --reload --port 8000
```

```bash
# Frontend (optional — the built UI is already served by FastAPI)
cd clinical_core/webapp1
npm install
npm run dev        # http://localhost:5173
```

Full instructions, Windows notes and troubleshooting: [`docs/SETUP.md`](docs/SETUP.md).

### Test with the bundled samples

```bash
curl -X POST http://localhost:8000/predict_dicom \
  -F "file=@docs/samples/sample-pneumonia.jpeg"
```

Two sample radiographs live in [`docs/samples/`](docs/samples) (one normal, one pneumonia) from the public Kaggle dataset.

### Automated smoke tests (CI)

[`tests/test_api.py`](tests/test_api.py) uses only the Python standard library and exercises the running API end to end against the bundled samples: `/health`, 15-label response shape, Grad-CAM output, and threshold behaviour (pneumonia sample flagged, normal sample not flagged).

```bash
# from clinical_core/, with the API running on port 8000 and ENABLE_CLIP=false
python tests/test_api.py --url http://localhost:8000
```

The same suite runs in GitHub Actions on every push via [`.github/workflows/ci.yml`](.github/workflows/ci.yml): it installs CPU-only PyTorch, boots the API with the bundled 39 MB checkpoint, and runs the smoke tests.

---

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the React dashboard |
| `GET` | `/health` | Model + validator status |
| `GET` | `/capabilities` | Supported formats and endpoints |
| `POST` | `/predict_dicom` | Analyse one image → 15 predictions + heatmap |

```json
{
  "status": "success",
  "patient_id": "PNG-Scan",
  "pneumonia_confidence": 0.988,
  "is_pneumonia_positive": true,
  "stage": "Early Stage",
  "predictions": { "Pneumonia/Infiltrate": "98.8%", "Cardiomegaly": "3.7%" },
  "heatmap": "<base64 PNG>",
  "disclaimer": "This is a research prototype and not a medical diagnosis. Not for clinical use."
}
```

`stage` is the demo API's heuristic probability band (for example `Early Stage` covers 0.15–0.40); the UI relabels these as Bands 1–4. It is display-only and is not clinical staging or disease progression.

Interactive docs: `http://localhost:8000/docs`.

---

## Project structure

```text
pneumonia-detection/
├── clinical_core/
│   ├── api/main.py              # FastAPI app, inference, Grad-CAM, static UI
│   ├── src/                     # dataset loaders, training & evaluation loops
│   ├── models/                  # DenseNet-121, Grad-CAM, trained checkpoint
│   ├── webapp/                  # compiled React bundle served by FastAPI
│   ├── webapp1/                 # React source (Vite + Tailwind)
│   ├── evaluation_results/      # intermediate dev evaluation runs (not final validation)
│   ├── train_*.py               # training / threshold-optimisation scripts
│   ├── Dockerfile
│   └── requirements.txt
├── docs/
│   ├── screenshots/  samples/
│   ├── PROJECT_REPORT.md  MODEL_PERFORMANCE.md  DATASET.md
│   ├── ARCHITECTURE.md  GRADCAM.md  SETUP.md  FINETUNING.md
│   └── research-paper.pdf
├── tests/
├── render.yaml
├── CITATION.cff
├── NOTICE.md
└── LICENSE
```

---

## Research paper

> **Deep Learning-Based Pneumonia Detection from Chest X-Rays Using DenseNet-121**
> Shreedhar Dholwade, Kalpesh Bhanvase, **Premanand Gawali**, Vishal Yadav
> *International Research Journal of Modernization in Engineering Technology and Science (IRJMETS)*, ISSN 2582-5208 — April 2026
> DOI: pending · [Read the paper](https://www.irjmets.com/paperdetail.php?paperId=beae9a5e7e0e51ba28a5889f383afa76) · [PDF copy](docs/research-paper.pdf)

```bibtex
@article{dholwade2026pneumonia,
  title   = {Deep Learning-Based Pneumonia Detection from Chest X-Rays Using DenseNet-121},
  author  = {Dholwade, Shreedhar and Bhanvase, Kalpesh and Gawali, Premanand and Yadav, Vishal},
  journal = {International Research Journal of Modernization in Engineering Technology and Science},
  issn    = {2582-5208},
  year    = {2026},
  month   = {April},
  url     = {https://www.irjmets.com/paperdetail.php?paperId=beae9a5e7e0e51ba28a5889f383afa76}
}
```

---

## Deployment

The repo ships a [`render.yaml`](render.yaml) blueprint and a Dockerfile.

| Setting | Value |
|---|---|
| Service | Docker web service |
| Root directory | `clinical_core` |
| Health check | `/health` |
| Instance | Free (512 MB) — sleeps after inactivity, so the first request may take ~1 min |
| Env var | `ENABLE_CLIP=false` (CLIP adds ~600 MB RAM; enable it on a larger instance) |

For larger instances or other hosts (Cloud Run, Hugging Face Spaces), see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Limitations

- **Not a medical device.** No clinical validation, regulatory clearance (FDA/CE), or use on real patients; outputs must not guide diagnosis, triage, discharge, or treatment.
- Chest radiographs only — no CT, MRI or ultrasound.
- Trained mostly on adult, frontal (PA/AP) views.
- Multi-label model scores are not a radiology report.
- Grad-CAM shows where the network is most activated; it does not prove a lesion location.
- The 15-label mapping across two source datasets must be respected on retraining (see [`docs/DATASET.md`](docs/DATASET.md)).
- The optional CLIP input check is disabled on the public Render demo (`ENABLE_CLIP=false`) to fit the free-tier memory limit.

## Roadmap

- [ ] Calibrated per-class thresholds and conformal prediction sets
- [ ] External multi-site validation with subgroup analysis
- [ ] Paediatric subgroup evaluation
- [ ] Grad-CAM validation against radiologist annotations (research collaboration)
- [ ] Lightweight ONNX export for low-resource research use

---

## Licence

Code released under the [MIT Licence](LICENSE). See [NOTICE.md](NOTICE.md) for scope and the research-prototype disclaimer. The paper is © IRJMETS and the datasets remain under their original Kaggle terms. This project is for research and education only.
