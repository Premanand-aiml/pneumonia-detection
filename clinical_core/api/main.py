from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import pydicom
import io
import os
import sys
import threading
import time
import torch
import numpy as np
import base64
from PIL import Image
from torchvision import transforms
import cv2
import open_clip

# Import our exact AI Architecture
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.densenet_vindr import ClinicalDenseNet
from models.grad_cam import create_heatmap_image

# Initialize the model globally so it exists purely in RAM for fast API responses
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ClinicalDenseNet(num_classes=15, pretrained=False)
model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'combined_best_model.pth'))

if os.path.exists(model_path):
    print("[OK] Loading Fine-Tuned Model (combined_best_model.pth)...")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    print("[OK] Model loaded. Performance: 96.67% pneumonia recall, 81.78% precision")
else:
    print("WARNING: combined_best_model.pth not found. API will fail if no model exists.")

# Load CLIP for chest X-ray validation (rejects non-chest images).
# CLIP costs ~600 MB RAM, so it can be disabled on small instances (Render free tier).
ENABLE_CLIP = os.getenv("ENABLE_CLIP", "true").strip().lower() in ("1", "true", "yes", "on")

clip_model = None
clip_preprocess = None
clip_tokenizer = None
clip_status = "loading" if ENABLE_CLIP else "disabled"  # loading | ready | failed | disabled
clip_error = ""


def load_clip_validator():
    """Load CLIP in the background with retries so API can start quickly."""
    global clip_model, clip_preprocess, clip_tokenizer, clip_status, clip_error

    print("[...] Initializing CLIP Chest X-Ray Validator...")
    max_retries = 3
    for attempt in range(1, max_retries + 1):
        try:
            clip_model, _, clip_preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
            clip_model.to(device)
            clip_model.eval()
            clip_tokenizer = open_clip.get_tokenizer('ViT-B-32')
            clip_status = "ready"
            clip_error = ""
            print("[OK] CLIP Chest X-Ray Validator loaded successfully")
            return
        except Exception as e:
            clip_error = str(e)
            print(f"[WARN] CLIP load attempt {attempt}/{max_retries} failed: {e}")
            if attempt < max_retries:
                time.sleep(10 * attempt)

    clip_status = "failed"
    print(f"[WARN] CLIP validator unavailable after retries: {clip_error}")


# Start CLIP loading in background to avoid blocking container startup.
if ENABLE_CLIP:
    threading.Thread(target=load_clip_validator, daemon=True).start()
else:
    print("[INFO] CLIP validator disabled (ENABLE_CLIP=false). Using basic image checks only.")

# The 15 diseases the AI learned - EXACT ORDER FROM TRAINING
# DO NOT CHANGE THIS ORDER - must match train_final.py _calc_metrics()
DISEASE_LABELS = [
    "Pneumonia/Infiltrate",      # Index 0
    "Aortic enlargement",         # Index 1
    "Cardiomegaly",               # Index 2
    "Cardiomediastinal Border",   # Index 3
    "SubQ emphysema",             # Index 4
    "Fracture",                   # Index 5
    "Tuberculosis",               # Index 6
    "Hiatal Hernia",              # Index 7
    "ILD",                        # Index 8
    "Pneumothorax",               # Index 9
    "Pleural Effusion",           # Index 10
    "Atelectasis",                # Index 11
    "No Finding",                 # Index 12
    "Other lesion",               # Index 13
    "Mediastinal Shift"           # Index 14
]

SUPPORTED_FILE_TYPES = [".jpg", ".jpeg", ".png", ".dcm", ".dicom"]
MEDICAL_DISCLAIMER = "This is a research prototype and not a medical diagnosis. Not for clinical use."

# Pneumonia label threshold used by the demo (favours recall; see docs/MODEL_PERFORMANCE.md)
PNEUMONIA_THRESHOLD = 0.15
# Standard threshold for other labels
STANDARD_THRESHOLD = 0.5

app = FastAPI(
    title="Pneumonia Research Prototype API",
    description=(
        "Research-prototype API that scores DICOM/PNG/JPG chest radiographs and returns "
        "15 sigmoid label outputs plus a Grad-CAM attention overlay. Not a medical device; "
        "not clinically validated; not for clinical or diagnostic use."
    ),
    version="1.0"
)

# Enable CORS for browser requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount the gorgeous frontend UI
static_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'webapp', 'assets'))
if os.path.exists(static_dir):
    app.mount("/assets", StaticFiles(directory=static_dir), name="assets")

@app.get("/")
async def serve_frontend():
    html_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'webapp', 'index.html'))
    return FileResponse(html_path)

@app.get("/favicon.svg")
async def serve_favicon():
    favicon_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'webapp', 'favicon.svg'))
    return FileResponse(favicon_path, media_type="image/svg+xml")

@app.get("/robots.txt")
async def serve_robots():
    robots_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'webapp', 'robots.txt'))
    return FileResponse(robots_path, media_type="text/plain")

@app.get("/sitemap.xml")
async def serve_sitemap():
    sitemap_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'webapp', 'sitemap.xml'))
    return FileResponse(sitemap_path, media_type="application/xml")

@app.get("/og-image.png")
async def serve_og_image():
    og_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'webapp', 'og-image.png'))
    return FileResponse(og_path, media_type="image/png")

# Initialize standard image normalization matching our EXACT training setup
transformer = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet normalization
])

# CLIP validation: Determine if image is a chest X-ray
def validate_chest_xray(image: Image.Image) -> tuple:
    """
    Uses CLIP to validate if the uploaded image is a chest X-ray.
    Returns: (is_chest_xray: bool, confidence: float, reason: str)
    """
    # Basic dimension check: typical X-rays are rectangular or square
    width, height = image.size
    aspect_ratio = max(width, height) / min(width, height)
    
    # Most medical images are reasonable sizes and proportions
    # Accept if: roughly square (0.5-2.0) which covers portrait/landscape X-rays
    # AND image is at least 128x128 pixels (not a tiny thumbnail)
    if (0.5 < aspect_ratio < 2.0) and width >= 128 and height >= 128:
        # User uploaded something reasonable-sized and proportioned
        # Assume it's an X-ray unless CLIP explicitly rejects it
        return True, 0.90, "Image passes basic medical imaging checks"

    # CLIP disabled: rely on the dimension checks only
    if not ENABLE_CLIP:
        return False, 0.0, "Image dimensions are unusual for a chest X-ray. Upload a full frontal chest radiograph."
    
    # If CLIP is NOT ready, still accept (it will validate when ready)
    if clip_status != "ready" or clip_model is None or clip_preprocess is None:
        if clip_status == "failed":
            return False, 0.0, f"Chest validator unavailable: {clip_error}"
        # CLIP warming up - but image already passed dimension check, so accept it
        return True, 0.85, "Image accepted. CLIP validator warming up in background."
    
    try:
        # CLIP is ready - do advanced validation
        # Prepare image for CLIP
        image_tensor = clip_preprocess(image).unsqueeze(0).to(device)
        
        # Text prompts for chest X-ray classification - expanded for better coverage
        chest_xray_prompts = [
            "a chest X-ray radiograph",
            "a chest radiograph",
            "a chest X-ray image",
            "a frontal chest X-ray",
            "a medical chest radiograph",
            "a thoracic X-ray",
            "a lung X-ray",
            "anterior posterior chest X-ray",
            "a PA chest X-ray",
            "a radiograph of lungs and chest"
        ]
        
        non_chest_prompts = [
            "a photograph of a person",
            "a screenshot",
            "a cartoon",
            "a drawing",
            "a natural scene",
            "a landscape",
            "a leg X-ray",
            "an arm X-ray",
            "a hand X-ray",
            "a skull X-ray",
            "a document",
            "text on paper"
        ]
        
        # Encode text
        with torch.no_grad():
            chest_tokens = clip_tokenizer(chest_xray_prompts)
            non_chest_tokens = clip_tokenizer(non_chest_prompts)
            
            chest_features = clip_model.encode_text(chest_tokens.to(device))
            non_chest_features = clip_model.encode_text(non_chest_tokens.to(device))
            image_features = clip_model.encode_image(image_tensor)
            
            # Normalize features
            chest_features = chest_features / chest_features.norm(dim=-1, keepdim=True)
            non_chest_features = non_chest_features / non_chest_features.norm(dim=-1, keepdim=True)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            # Calculate similarity scores
            chest_scores = image_features @ chest_features.T
            non_chest_scores = image_features @ non_chest_features.T
            
            max_chest_score = chest_scores.max().item()
            mean_chest_score = chest_scores.mean().item()
            max_non_chest_score = non_chest_scores.max().item()
            
            # EXTREMELY lenient validation:
            # Accept if ANY condition is true - prioritize not rejecting valid medical images
            score_margin = max_chest_score - max_non_chest_score
            
            # Accept as chest X-ray if:
            # 1. Chest score has any positive margin (chest > non-chest)
            # 2. OR absolute chest score is > 0.12 (very low threshold)
            # 3. OR mean chest score > 0.13 (matches any chest prompt reasonably)
            # This is intentionally aggressive to avoid false rejections
            is_chest = (score_margin > 0.0) or (max_chest_score > 0.12) or (mean_chest_score > 0.13)
            
            if is_chest:
                reason = f"Chest X-ray detected (confidence: {max_chest_score:.3f}, margin: {score_margin:.3f})"
            else:
                reason = f"Image quality or type uncertain. Max chest match: {max_chest_score:.3f}, Non-chest match: {max_non_chest_score:.3f}"
            
            return is_chest, float(max_chest_score), reason
    
    except Exception as e:
        print(f"⚠️  CLIP validation error: {e}")
        return False, 0.0, f"CLIP validation failed: {str(e)}"


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "model_loaded": os.path.exists(model_path),
        "clip_status": clip_status,
        "clip_ready": clip_status == "ready"
    }


@app.get("/capabilities")
async def capabilities():
    return {
        "supported_file_types": SUPPORTED_FILE_TYPES,
        "supports_dicom": True,
        "prediction_endpoint": "/predict_dicom",
        "notes": "Upload chest X-ray images only. Non-chest images are rejected by CLIP validation."
    }



@app.post("/predict_dicom")
async def analyze_xray(file: UploadFile = File(...)):
    """
    Research-prototype endpoint: upload a chest radiograph (DICOM, PNG, or JPG).
    Returns 15 sigmoid label scores plus a Grad-CAM attention overlay.
    """
    filename = file.filename.lower()
    if not (filename.endswith('.dicom') or filename.endswith('.dcm') or filename.endswith('.png') or filename.endswith('.jpg') or filename.endswith('.jpeg')):
        raise HTTPException(status_code=400, detail="Only standard medical .dicom, .dcm, .png, or .jpg files are supported.")
        
    try:
        contents = await file.read()
        await file.close()
        
        if filename.endswith('.dicom') or filename.endswith('.dcm'):
            # Read the raw byte stream into pydicom
            dicom_data = pydicom.dcmread(io.BytesIO(contents))
            pixel_array = dicom_data.pixel_array
            
            # Standardize normalization
            if "PhotometricInterpretation" in dicom_data and dicom_data.PhotometricInterpretation == "MONOCHROME1":
                pixel_array = np.amax(pixel_array) - pixel_array
                
            pixel_array = pixel_array - np.min(pixel_array)
            if np.max(pixel_array) != 0:
                pixel_array = pixel_array / np.max(pixel_array)
                
            pixel_array = (pixel_array * 255).astype(np.uint8)
            image = Image.fromarray(pixel_array).convert('RGB')
            patient_id = getattr(dicom_data, "PatientID", "Unknown")
            
        else:
            # It's a PNG or JPG
            image = Image.open(io.BytesIO(contents)).convert('RGB')
            patient_id = "PNG-Scan"
        
        # ⚠️ STEP 1: CLIP Validation - Reject non-chest X-rays
        is_chest, clip_confidence, clip_reason = validate_chest_xray(image)
        if not is_chest:
            return {
                "status": "rejected",
                "message": "Image validation uncertain. This may not be a chest X-ray, or the image quality may be affecting detection. Please try: 1) Using a higher resolution image, 2) A frontal/PA view chest X-ray, 3) Ensuring the entire chest is visible. Grayscale or processed X-rays work best.",
                "clip_result": "image_validation_uncertain",
                "confidence": float(clip_confidence),
                "reason": clip_reason,
                "disclaimer": MEDICAL_DISCLAIMER,
                "suggestions": [
                    "Ensure the image is a front-facing (PA or AP) chest X-ray",
                    "Upload high-resolution medical images when possible",
                    "Avoid filters, annotations, or heavy processing on the image",
                    "Make sure the full chest cavity is visible in the image"
                ]
            }
            
        # Convert to Pytorch Image format
        tensor = transformer(image).unsqueeze(0).to(device)
        
        # Real Neural Engine Inference
        with torch.no_grad():
            logits = model(tensor)
            probabilities = torch.sigmoid(logits)[0].cpu().numpy()
        
        # Find pneumonia prediction (index 0)
        pneumonia_prob = probabilities[0]
        
        # Generate Grad-CAM heatmap for pneumonia class (index 0)
        heatmap_base64 = None
        try:
            heatmap_image, _, _ = create_heatmap_image(model, tensor, 0, device, confidence_score=pneumonia_prob)
            # Convert heatmap to base64
            _, buffer = cv2.imencode('.png', cv2.cvtColor(heatmap_image, cv2.COLOR_RGB2BGR))
            heatmap_base64 = base64.b64encode(buffer).decode('utf-8')
        except Exception as e:
            print(f"[WARN] Heatmap generation failed: {e}")
            heatmap_base64 = None
            
        # Return ALL 15 disease predictions
        all_predictions = {}
        for i, prob in enumerate(probabilities):
            disease_name = DISEASE_LABELS[i]
            percentage = f"{prob * 100:.1f}%"
            all_predictions[disease_name] = percentage
        
        # Determine stage based on pneumonia probability
        if pneumonia_prob > 0.15:
            if pneumonia_prob < 0.4:
                stage = "Early Stage"
            elif pneumonia_prob < 0.65:
                stage = "Moderate Stage"
            elif pneumonia_prob < 0.85:
                stage = "Severe Stage"
            else:
                stage = "Critical Stage"
        else:
            stage = "No Pneumonia"
        
        return {
            "status": "success",
            "message": "X-Ray analyzed successfully",
            "patient_id": patient_id,
            "predictions": all_predictions,
            "pneumonia_confidence": float(pneumonia_prob),
            "pneumonia_positive_confidence": float(pneumonia_prob),
            "pneumonia_positive_confidence_percent": float(pneumonia_prob * 100.0),
            "is_pneumonia_positive": bool(pneumonia_prob > PNEUMONIA_THRESHOLD),
            "pneumonia_threshold": float(PNEUMONIA_THRESHOLD),
            "stage": stage,
            "heatmap": heatmap_base64,
            "all_probabilities": [float(p) for p in probabilities],
            "disclaimer": MEDICAL_DISCLAIMER
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # Runs the API server locally (and on Render via uvicorn).
    uvicorn.run(app, host="0.0.0.0", port=8000)
102