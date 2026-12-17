# Setup guide

## Requirements

| Tool | Version |
|---|---|
| Python | 3.10+ (3.10 recommended) |
| Node.js | 20+ (only for frontend development) |
| Docker | any recent version (optional) |
| RAM | 4 GB minimum, 8 GB recommended |
| GPU | optional — CUDA speeds up inference; CPU works |

The trained checkpoint `clinical_core/models/combined_best_model.pth` (≈39 MB) is committed to the repository, so no download step is needed.

---

## 1. Backend (FastAPI)

```bash
git clone https://github.com/Premanand-aiml/pneumonia-detection.git
cd pneumonia-detection

python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r clinical_core/requirements.txt

cd clinical_core
uvicorn api.main:app --reload --port 8000
```

Open <http://localhost:8000> — the API also serves the compiled React UI.

Health check:

```bash
curl http://localhost:8000/health
# {"status":"ok","model_loaded":true,"clip_status":"disabled","clip_ready":false}
```

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `ENABLE_CLIP` | `true` | Load the OpenCLIP chest-X-ray validator. Set to `false` to save ~600 MB RAM (needed on 512 MB hosts). |
| `PORT` | `8080` | Port used by the Docker `CMD`. |

---

## 2. Frontend (development only)

The production bundle is already committed in `clinical_core/webapp/`, so you only need this when changing the UI.

```bash
cd clinical_core/webapp1
npm install
npm run dev          # http://localhost:5173
```

The dev server calls `http://localhost:8000` automatically. To point it elsewhere:

```bash
# .env.local
VITE_API_BASE_URL=https://your-backend.example.com
```

Rebuild and publish the bundle after UI changes:

```bash
npm run build
# copy the generated files over the served bundle
Copy-Item dist\* ..\webapp\ -Recurse -Force      # PowerShell
# cp -r dist/* ../webapp/                        # bash
```

---

## 3. Docker

```bash
cd clinical_core
docker build -t pneumonia-ai .
docker run -p 8080:8080 pneumonia-ai
```

Open <http://localhost:8080>. Build takes a few minutes the first time (PyTorch + model weights). The Dockerfile installs **CPU-only** PyTorch to keep the image small.

---

## 4. Smoke test

```bash
# one pneumonia example and one normal example ship with the repo
curl -X POST http://localhost:8000/predict_dicom \
  -F "file=@docs/samples/sample-pneumonia.jpeg"

curl -X POST http://localhost:8000/predict_dicom \
  -F "file=@docs/samples/sample-normal.jpeg"
```

Or run the scripted test:

```bash
python tests/test_api.py --url http://localhost:8000
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Port 8000 already in use` | `Get-NetTCPConnection -LocalPort 8000` → stop the process, or use `--port 8001` |
| `combined_best_model.pth not found` | Run uvicorn from `clinical_core/` so the relative path resolves |
| CLIP download slow / fails | Set `ENABLE_CLIP=false`; CLIP is optional and only used for out-of-distribution rejection |
| Out of memory | Disable CLIP, use a larger instance, or export to ONNX |
| `torch` installs 2 GB of CUDA wheels | `pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision` |
