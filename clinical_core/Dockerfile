FROM python:3.10-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libgomp1 is required by the CPU PyTorch wheels
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first so pip does not pull the ~2 GB CUDA wheels.
# PyPI is added as an extra index because the PyTorch CPU index does not mirror
# every dependency (typing-extensions, sympy, ...); --prefer-binary keeps pip on
# wheels instead of falling back to source builds that need flit_core.
RUN pip install --upgrade pip \
    && pip install \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        --prefer-binary \
        torch torchvision

COPY requirements.txt .
RUN pip install -r requirements.txt

# Application code and the compiled React bundle served by FastAPI
COPY api/ /app/api/
COPY webapp/ /app/webapp/

# Model definition + Grad-CAM + the deployed checkpoint
RUN mkdir -p /app/models
COPY models/densenet_vindr.py /app/models/densenet_vindr.py
COPY models/grad_cam.py /app/models/grad_cam.py
COPY models/combined_best_model.pth /app/models/combined_best_model.pth

EXPOSE 8080

# Render / Cloud Run provide PORT; fall back to 8080 locally
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
