# Architecture

## Request flow

```text
Browser (React 19 + Vite)
   │  POST /predict_dicom  (multipart/form-data)
   ▼
FastAPI (api/main.py)
   │
   ├─ 1. Extension check (.dcm / .dicom / .png / .jpg / .jpeg)
   ├─ 2. Decode: pydicom → normalise to 8-bit RGB, or Pillow for PNG/JPG
   ├─ 3. Optional CLIP validation (ENABLE_CLIP=true)
   ├─ 4. Transform: resize 224×224, ImageNet normalisation
   ├─ 5. DenseNet-121 forward pass → 15 sigmoid probabilities
   ├─ 6. Grad-CAM for the pneumonia class → heatmap overlay
   └─ 7. JSON response (predictions, stage, base64 heatmap)
```

The same FastAPI process serves `/` and `/assets/*` from `clinical_core/webapp/`, so the deployment is a single container with one origin. The frontend resolves its API base as:

```js
const isDevelopment = ['localhost', '127.0.0.1'].includes(window.location.hostname);
export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL
  || (isDevelopment ? 'http://localhost:8000' : window.location.origin);
```

## Components

| Component | File | Notes |
|---|---|---|
| API + inference | `clinical_core/api/main.py` | Model loaded once at import time |
| Network | `clinical_core/models/densenet_vindr.py` | DenseNet-121, 15-class head |
| Explainability | `clinical_core/models/grad_cam.py` | Hooks on the last dense block |
| Dataset loaders | `clinical_core/src/combined_dataset.py`, `dataset.py` | 15-position label vectors |
| Training | `clinical_core/train_final.py`, `train_optimized.py` | BCEWithLogits, pneumonia weight 30 |
| Threshold tuning | `clinical_core/optimize_threshold.py` | Selects 0.15 operating point |
| UI source | `clinical_core/webapp1/` | React + Tailwind, built to `webapp/` |

## Resource profile

| Configuration | RAM (approx.) | Fits Render Free (512 MB)? |
|---|---:|---|
| DenseNet-121 only, CLIP disabled | 500–700 MB | borderline — verify in logs |
| DenseNet-121 + CLIP ViT-B/32 | 1.2–1.5 GB | no |

If the free instance is killed for memory, either keep `ENABLE_CLIP=false` and accept the risk, or move to a 2 GB instance / Hugging Face Spaces (free CPU tier: 2 vCPU, 16 GB).

## Hosting options

| Host | Free tier | Notes |
|---|---|---|
| **Render** | 512 MB, sleeps after 15 min | `render.yaml` included; cold start ≈ 1 min |
| **Hugging Face Spaces** | 2 vCPU / 16 GB, sleeps when idle | Best zero-cost option for PyTorch + Grad-CAM |
| **Google Cloud Run** | 180k vCPU-s + 360k GiB-s / month | Scale-to-zero keeps a demo near $0; avoid `min-instances: 1` |
| **AWS** | none suitable | App Runner ≈ $57/mo always-on; Fargate + ALB ≈ $35/mo |

## Design decisions

1. **Single container, single origin** — no CORS or two-service deployment to maintain.
2. **Synchronous inference** — a single image is ~0.5 s; no queue needed at demo scale.
3. **Model loaded at startup** — avoids per-request disk reads; costs ~1 min cold start.
4. **Grad-CAM generated server-side** — the client receives a ready PNG, keeping the UI thin.
5. **Threshold 0.15 for pneumonia** — screening-oriented recall/precision trade-off.
6. **CLIP optional** — improves out-of-distribution rejection but dominates memory use.
