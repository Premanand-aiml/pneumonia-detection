# Model Performance & Evaluation Notes

> **Research prototype only.** This project is **not a medical device**, has **not been clinically validated**, and has no regulatory clearance. Nothing in this document is medical advice or a clinical claim.

## Headline metrics (paper-reported)

The numbers below are as reported in the co-authored IRJMETS paper (April 2026) for the pneumonia output head, evaluated by the authors on 3,000 held-out images.

| Metric | Paper-reported value |
|---|---:|
| Sensitivity (recall) | **94.75%** |
| Specificity | **83.11%** |
| Precision | **74.52%** |
| F1-score | **0.8343** |
| AUC-ROC | **0.9235** |
| Accuracy | **87.10%** |
| Inference latency (GPU) | **452 ms / image**; 10 images in 1.85 s |

**Attribution:** these values come from the paper and have **not been independently reproduced** by the evaluation artifacts committed to this repository. They should not be described as validated or reproduced by this repo.

## Operating threshold

The paper's threshold analysis reports several operating points on the pneumonia head, including:

| Pneumonia threshold | Sensitivity | Specificity | Precision | F1 |
|---:|---:|---:|---:|---:|
| 0.15 | 96.89% | 76.45% | 70.34% | 0.816 |
| 0.30 | 94.75% | 83.11% | 74.52% | 0.834 |

- The paper selected **0.15** to favour sensitivity over precision.
- The live demo also defaults to `PNEUMONIA_THRESHOLD=0.15`. At startup the API logs the project's earlier training-report figures — **96.67% recall / 81.78% precision / 1.2 s latency** — which are project-reported numbers separate from the paper's held-out evaluation.
- The API derives a `"stage"` string from the pneumonia probability (bins: 0.15–0.40, 0.40–0.65, 0.65–0.85, >0.85). The UI labels this a **probability band**; it is a display heuristic, **not** clinical staging or a measure of disease progression.
- Lowering a threshold trades false negatives for false positives. Neither operating point makes the prototype safe for clinical use.

## What the committed evaluation files are

The repository contains development artifacts that are often confused with the paper's final evaluation:

| File(s) | What it contains | How to cite it |
|---|---|---|
| `clinical_core/evaluation_results/evaluation_metrics_*.json` | Intermediate threshold-0.5 development runs on the 15-class head; several classes have zero recall (macro recall ≈ 0.07) | Development history only — **not** final validation |
| `clinical_core/models/combined_test_results_20260404_000607.json` | Dev test pass on a **624-image subset**: pneumonia head recall 98.2%, precision 79.3%; the other 14 classes show zero recall in this snapshot | Intermediate dev artifact — **not** the 3,000-image paper evaluation |
| `clinical_core/models/threshold_optimization.json` | Threshold sweep on the same 624-image subset | Intermediate dev artifact |
| `clinical_core/models/*training_history*.json` | Training/validation curves from training runs | Training logs — not held-out test results |

These files are useful for debugging and development history, but they are **not** an independent reproduction of the paper's metrics and should not be presented as one.

## Architecture & training setup

As documented in the co-authored paper and training scripts:

- **Base model:** DenseNet-121 (ImageNet pre-trained), fine-tuned with a 15-output multi-label head
- **Input:** 224×224 RGB chest radiographs
- **Loss:** `BCEWithLogitsLoss` with a higher pneumonia class weight (30.0)
- **Optimizer:** SGD (`lr=5e-5`, momentum 0.9, weight decay 1e-4)
- **Scheduler:** `CosineAnnealingLR` (`T_max=10`, `eta_min=1e-6`)
- **Training data:** 20,216 images combined from the Kaggle Paul Mooney chest X-ray pneumonia dataset (5,216 images) and the VinBigData chest X-ray abnormalities dataset (15,000 images), mapped to a shared 15-position label vector
- **Held-out evaluation (paper-reported):** 3,000 images

Raw datasets and label-mapping caveats are documented in [`DATASET.md`](DATASET.md).

## Intended use and limitations

- **Research, education, and model debugging only.** This is not a clinical decision support tool and not a medical device.
- **Not clinically validated; no FDA/CE clearance.** Do not use outputs to screen, triage, discharge, diagnose, or treat patients.
- **No external validation.** Performance on other scanners, populations, age groups, or disease prevalence is unknown and may be substantially worse.
- **Coarse explainability.** Grad-CAM heatmaps show regions that contributed to a model score; they are not lesion localization and do not prove disease presence or absence.
- **Not a replacement for a radiologist** — in any future research evaluation, qualified professionals would need to review outputs, and clinical use would require regulatory approval.

## Running locally

```bash
cd clinical_core
# optional input validation (uses ~600 MB extra RAM)
# export ENABLE_CLIP=true
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Then open `http://localhost:8000`. See [`SETUP.md`](SETUP.md) for details.

## References

- Dataset: VinBigData (15,000 images) + Paul Mooney chest X-ray pneumonia dataset (5,216 images)
- Held-out evaluation reported in the paper: 3,000 images
- Architecture: DenseNet-121 transfer learning
- Co-authored paper: *Deep Learning-Based Pneumonia Detection from Chest X-Rays Using DenseNet-121*, IRJMETS, April 2026 — [paper page](https://www.irjmets.com/paperdetail.php?paperId=beae9a5e7e0e51ba28a5889f383afa76)

---

**Last Updated:** December 2026  
**Model Status:** Research prototype — not clinically validated, not a medical device
