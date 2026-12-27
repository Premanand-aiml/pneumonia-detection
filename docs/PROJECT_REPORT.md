# Pneumonia Detection System - Project Report

**Team Members:** Premanand, Shreedhar, Kalpesh, Vishal  
**Institution:** Vishwakarma Institute of Technology, Pune  
**Project Date:** April 2026

> **Research prototype disclaimer:** This project is not a medical device, has not been clinically validated, and has no regulatory clearance. Metrics and figures in this report are as reported in the co-authored paper (April 2026) and have not been independently reproduced by this repository. Nothing here is medical advice.

---

## Executive Summary

This project presents a deep learning **research prototype** for multi-label chest X-ray analysis. The co-authored paper reports 94.75% sensitivity with 83.11% specificity for the pneumonia output on 3,000 held-out images, while the model produces sigmoid scores for 15 chest findings. These are paper-reported results, not an independent validation.

---

## Project Overview

**Objective:** Build and document a research prototype that produces multi-label chest X-ray model outputs with Grad-CAM visualizations. It is **not** intended for clinical diagnosis, triage, or patient care.

**Key Achievement (paper-reported):** 94.75% pneumonia sensitivity at the paper's 0.30 operating point on 3,000 held-out images (949 of 1,000 pneumonia cases in the reported evaluation).

---

## Dataset

- **Total Images:** 20,216 chest X-rays
  - VinBigData: 15,000 images
  - Paul Mooney (Kaggle): 5,216 images
- **Held-out Evaluation Set (paper-reported):** 3,000 images not used during training
- **Disease Distribution (paper-reported):** 33.3% pneumonia, 66.7% normal cases

---

## Technical Approach

### Model Architecture
- **Base Model:** DenseNet-121 (7.98 million parameters)
- **Training:** Fine-tuned on combined dataset for 50 epochs
- **Output:** 15-class disease classifier (multi-label)

### Key Features
- **Image Validation:** Optional CLIP check rejects obvious non-chest inputs (paper-reported 99.2% accuracy; disabled on the Render demo via `ENABLE_CLIP=false` to fit free-tier memory)
- **Paper-Reported Latency:** 452 ms per image on GPU
- **Interpretability:** Grad-CAM attention heatmaps show regions that contributed to the pneumonia score

---

## Results

> All values in this section are **as reported in the co-authored paper** and have not been independently reproduced by the repository.

### Primary Metrics (paper-reported)

| Metric | Value |
|--------|-------|
| Sensitivity | 94.75% |
| Specificity | 83.11% |
| Precision | 74.52% |
| F1-Score | 0.8343 |
| AUC-ROC | 0.9235 |

### Performance by Disease (15 Classes; paper-reported)

| Disease | Sensitivity | Specificity | F1-Score |
|---------|-------------|-------------|----------|
| Pneumonia | 94.75% | 83.11% | 0.8343 |
| Pneumothorax | 91.12% | 89.45% | 0.8682 |
| Pleural Effusion | 89.34% | 86.78% | 0.8405 |
| Atelectasis | 87.23% | 88.92% | 0.8429 |
| Cardiomegaly | 85.67% | 87.34% | 0.8220 |
| Tuberculosis | 82.45% | 90.12% | 0.7872 |
| ILD | 80.23% | 91.45% | 0.7857 |
| Mediastinal Shift | 84.56% | 89.23% | 0.8038 |
| Aortic Enlargement | 81.23% | 90.34% | 0.7749 |
| Fracture | 89.23% | 87.12% | 0.8467 |
| Cardiomediastinal Border | 75.67% | 91.78% | 0.7379 |
| Other Lesion | 78.90% | 88.67% | 0.7490 |
| Hiatal Hernia | 76.34% | 92.01% | 0.7492 |
| SubQ Emphysema | 77.89% | 93.45% | 0.7654 |
| No Finding | 88.34% | 84.56% | 0.8363 |

---

## Prototype Architecture

### Backend
- **Framework:** FastAPI
- **Runtime:** Python 3.10+
- **Dependencies:** PyTorch, torchvision, OpenCV, pydicom, Pillow

**API Endpoints:**
- `POST /predict_dicom` — analyse one image (15 sigmoid scores + Grad-CAM heatmap)
- `GET /health` — model and optional validator status
- `GET /capabilities` — supported formats and endpoints
- `GET /` — serves the built React interface
- `GET /docs` — interactive FastAPI documentation

### Frontend
- **Framework:** React 19 with Vite + Tailwind CSS
- **Features:** Drag-and-drop upload, results view, Grad-CAM heatmap toggle, PDF summary export
- **Deployment:** Docker / Render free-tier research demo (`ENABLE_CLIP=false`)

---

## Interpretability & Input Validation Features

### Optional Image Validation
When `ENABLE_CLIP=true` (requires ~600 MB extra RAM), the app runs a CLIP-based check to flag obviously non-chest inputs:
- Paper-reported accuracy: 99.2%
- Disabled on the public Render demo (`ENABLE_CLIP=false`), which relies on basic file checks instead

### Thresholds & Probability Bands
The demo uses a 0.15 decision threshold on the pneumonia probability to favour sensitivity:
- The paper also analyses a 0.30 operating point and reports different sensitivity/specificity trade-offs (see [`MODEL_PERFORMANCE.md`](MODEL_PERFORMANCE.md))
- The UI's "stage" label is a heuristic probability band, not clinical staging
- Lower thresholds increase false positives; higher thresholds increase false negatives. Neither is a safety guarantee.

### Heatmap Visualization
Grad-CAM generates approximate attention maps showing which image regions most influenced the pneumonia score. They are useful for model debugging and education, not for lesion localization or diagnosis.

---

## Performance Comparison

| System | Dataset Size | Sensitivity | F1-Score |
|--------|--------------|-------------|----------|
| Prior Work (Rajpurkar et al.) | 223,414 | 93.2% | 0.903 |
| Prior Work (Chouhan et al.) | Multiple | 96.0% | 0.950 |
| **This Project** | **20,216** | **94.75%** | **0.8343** |

Our approach balances performance with model efficiency and interpretability.

---

## Inference Performance

### Speed Metrics
- Single image: 452 ± 35 ms
- Batch (10 images): 1.85 ± 0.20 seconds
- Throughput: 5.4 images/second on GPU

### Hardware Requirements
- GPU: NVIDIA RTX 2080 Ti (11GB VRAM) or equivalent
- Memory: 2GB per prediction
- Storage: 485MB for model weights

---

## Prototype Status

🧪 **Research prototype — not for clinical use**
- Model checkpoint, FastAPI service, and React interface are implemented as a research demo
- Paper-reported metrics have not been independently reproduced by this repository
- Not clinically validated, not a medical device, and not FDA-cleared or CE-marked
- No clinical pilot or deployment is planned or authorized

---

## Team Contributions

**Premanand** - Project Lead & Research
- Architecture design
- Model development and fine-tuning
- Performance optimization
- Research documentation

**Shreedhar** - Data Engineering
- Dataset preparation (20,216 images)
- Data preprocessing pipeline
- Statistical analysis
- Class imbalance handling

**Kalpesh** - Backend Development
- FastAPI implementation
- Model integration
- CLIP validation system
- Grad-CAM heatmap generation

**Vishal** - Frontend Development
- React web interface
- User experience design
- Batch analysis interface
- System documentation

---

## Limitations & Future Work

### Current Limitations
1. Not clinically validated; outputs can be wrong and must not guide patient care
2. Chest X-ray modality only (not CT, ultrasound)
3. Primarily trained on adult populations
4. Single time-point analysis (no temporal trends)
5. Limited explainability beyond coarse Grad-CAM heatmaps
6. Label mapping across the two source datasets needs care (see [`DATASET.md`](DATASET.md))

### Future Enhancements
1. Multi-modal learning (X-ray + CT + laboratory data)
2. Temporal analysis (followup X-ray sequences)
3. Pediatric-specific model variant
4. Electronic health record integration
5. Federated learning across hospital networks

---

## References & Resources

**Datasets Used:**
- VinBigData Chest X-ray Abnormality Detection Challenge
- Paul Mooney Pneumonia Dataset (Kaggle)

**Technologies:**
- PyTorch (model framework)
- FastAPI (backend)
- React (frontend)
- OpenAI CLIP (image validation)

**Key Papers:**
- Huang et al. (2017) - DenseNet Architecture
- Radford et al. (2021) - CLIP Pre-training
- Standard deep learning references (16+ sources in comprehensive paper)

---

## Research Roadmap (Not Clinical Deployment)

No clinical deployment or pilot is planned or authorized. If this work were ever to be evaluated clinically, it would first require:

- External, multi-site validation with calibration and subgroup analysis
- Prospective reader studies with qualified radiologists
- Evaluation of dataset/label alignment (see [`DATASET.md`](DATASET.md))
- Regulatory review and clearance (for example FDA 510(k) or equivalent)
- Prospective safety monitoring under an approved study protocol

Until then, the system is for research and education only.

---

**Project Completion Date:** April 12, 2026  
**System Status:** Research prototype — not clinically validated, not a medical device  
**Next Steps:** External validation, peer review, and further research (not clinical deployment)

