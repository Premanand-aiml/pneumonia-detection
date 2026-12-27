# Presentation Outline — Pneumonia Detection Research Prototype

> **Research and education only.** This project is not a medical device, has not been
> clinically validated, and has no regulatory clearance. Metrics below are as reported in
> the co-authored IRJMETS paper (April 2026) and have not been independently reproduced by
> this repository. Do not present any output as a diagnosis or clinical recommendation.

## 1. Title slide (30 seconds)

- **Title:** *Deep Learning-Based Pneumonia Detection from Chest X-Rays Using DenseNet-121*
- **Team:** Shreedhar Dholwade, Kalpesh Bhanvase, Premanand Gawali, Vishal Yadav — Vishwakarma Institute of Technology, April 2026
- **Framing:** "A research prototype that explores 15-label chest X-ray scoring with Grad-CAM attention maps. It is not a diagnostic tool."

## 2. Problem & objective

- Chest radiographs are interpreted by qualified radiologists; the project explores whether a
  transfer-learned DenseNet-121 can produce useful pneumonia-related scores and an inspectable
  attention map.
- **Objective:** build and document a reproducible research prototype (model, API, UI) — not a
  clinical product.
- **Scope:** chest X-rays only (frontal views); no CT, MRI, or other modalities.

## 3. Data

- Combined training set: **20,216 images** — VinBigData chest X-ray abnormalities (15,000) +
  Paul Mooney chest X-ray pneumonia dataset (5,216), mapped to a shared 15-position label vector.
- **Held-out evaluation (paper-reported):** 3,000 images not used during training.
- Raw datasets are **not redistributed**; see [`DATASET.md`](DATASET.md) for download links and
  label-mapping caveats across the two sources.

## 4. Method

- **Backbone:** DenseNet-121 (ImageNet pre-trained) with a 15-output multi-label head.
- **Input:** 224×224 RGB, ImageNet normalization.
- **Loss:** `BCEWithLogitsLoss` with a higher pneumonia class weight.
- **Optimizer:** SGD (`lr=5e-5`, momentum 0.9, weight decay 1e-4); `CosineAnnealingLR`.
- **Explainability:** Grad-CAM computed from model gradients/activations for the pneumonia output.
- **System:** FastAPI backend (`/predict_dicom`, `/health`, `/capabilities`) serving a
  compiled React 19 + Vite + Tailwind UI in a single container.
- **Optional input check:** CLIP-based chest X-ray check; disabled on the public Render demo
  (`ENABLE_CLIP=false`) because of memory limits. Basic dimension checks still apply.

## 5. Results (paper-reported, not independently reproduced)

| Metric (pneumonia label) | Paper-reported value |
|---|---:|
| Sensitivity (recall) | **94.75%** |
| Specificity | **83.11%** |
| Precision | **74.52%** |
| F1-score | **0.8343** |
| AUC-ROC | **0.9235** |
| Accuracy | **87.10%** |
| Inference latency (GPU) | **452 ms / image**; 10 images in 1.85 s |

**Threshold context (paper-reported):**

| Pneumonia threshold | Sensitivity | Specificity | Precision | F1 |
|---:|---:|---:|---:|---:|
| 0.15 | 96.89% | 76.45% | 70.34% | 0.816 |
| 0.30 | 94.75% | 83.11% | 74.52% | 0.834 |

- The paper selects 0.15 to favour recall over precision. The demo API also defaults to
  `PNEUMONIA_THRESHOLD=0.15`.
- The API startup log prints earlier project-reported figures (**96.67% recall / 81.78%
  precision / 1.2 s latency**). These are separate from the paper's held-out results.
- Committed JSON files under `clinical_core/evaluation_results/` and
  `clinical_core/models/*results*.json` are **intermediate development artifacts** (for
  example, threshold-0.5 runs or 624-image subsets), not the paper's final evaluation.

## 6. Demo walkthrough

- **Home:** overview with provenance labels for each metric (paper-reported vs. project-reported).
- **Pneumonia → Fast Analysis:** batch scoring of up to 10 images at the 0.15 demo threshold.
- **Pneumonia → Detailed Analysis:** single-image scores for all 15 labels, Grad-CAM toggle,
  API probability band (bands 1–4 displayed as a heuristic, not clinical staging), PDF summary.
- **15-Label Panel:** raw independent sigmoid scores for all 15 labels.
- **Live demo:** <https://pneumonia-detection-8l1f.onrender.com> (Render free tier; first request
  after inactivity can take ~1 minute; `ENABLE_CLIP=false`).

## 7. Limitations & responsible framing

- **Not a medical device.** No clinical validation, FDA/CE clearance, or use on real patients.
- No external multi-site validation; performance on other scanners, populations, and age groups
  is unknown.
- Grad-CAM shows approximate model attention for one output; it is not lesion localization.
- The 15-label mapping spans two source datasets and must be respected on retraining
  (see [`DATASET.md`](DATASET.md)).
- The committed committed-wide evaluation artifacts are not a reproduction of the paper metrics.

## 8. Future research (not clinical deployment)

No clinical deployment or pilot is planned or authorized. Further research could include:

- External, multi-site validation with calibration and subgroup analysis.
- Prospective reader studies with qualified radiologists.
- Regulatory review only if clinical evaluation were ever pursued.

## 9. Q&A quick answers

- **Is this ready for hospitals?** No. It is a research prototype, not clinically validated, and
  not a medical device.
- **Does it replace a radiologist?** No. Outputs are statistical scores for research and education.
- **Why threshold 0.15?** The paper selected a lower threshold to favour pneumonia recall,
  accepting lower precision; see the threshold table.
- **Did you validate on a separate dataset?** The paper reports held-out results; the repository's
  committed JSON files are intermediate development artifacts and not an independent validation.
- **Why is the first request slow?** The public demo runs on Render's free tier and sleeps when
  idle; cold start can take about a minute.
