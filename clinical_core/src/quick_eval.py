"""
Fresh evaluation with 0.3 threshold on newly trained Focal Loss model
"""
import torch
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.dataset import VinDrCXRDataset
from models.densenet_vindr import ClinicalDenseNet

DISEASE_LABELS = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation (Pneumonia)", "ILD", "Infiltration", "Lung Opacity", "Nodule/Mass",
    "Other lesion", "Pleural effusion", "Pleural thickening", "Pneumothorax",
    "Pulmonary fibrosis", "No finding (Healthy)"
]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}\n")

# Load fresh model
model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'best_clinical_model.pth'))
print(f"Loading model from: {model_path}")
print(f"File exists: {os.path.exists(model_path)}")
print(f"File modified: {os.path.getmtime(model_path)}\n")

model = ClinicalDenseNet(num_classes=15, pretrained=False)
model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
model.to(device)
model.eval()
print("✅ Model loaded\n")

# Load data
csv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'vinbigdata', 'train.csv'))
img_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'vinbigdata', 'train'))

from torch.utils.data import random_split
def custom_collate(batch):
    images = torch.stack([item[0] for item in batch])
    labels = torch.stack([item[1] for item in batch])
    bboxes = [item[2] for item in batch]
    return images, labels, bboxes

dataset = VinDrCXRDataset(csv_path, img_dir)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
_, val_dataset = random_split(dataset, [train_size, val_size])
loader = DataLoader(val_dataset, batch_size=32, shuffle=False, collate_fn=custom_collate)

print(f"Validation set: {len(val_dataset)} samples\n")

# Inference
print("Running inference with **0.3 threshold**...\n")
all_probs = []
all_labels = []

with torch.no_grad():
    for images, labels, _ in tqdm(loader, desc="Processing"):
        images = images.to(device)
        logits = model(images)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy())

all_probs = np.concatenate(all_probs)
all_labels = np.concatenate(all_labels)

print("\n" + "=" * 80)
print("RESULTS WITH 0.3 THRESHOLD")
print("=" * 80 + "\n")

# Critical diseases
critical = {
    4: "🔴 Consolidation (Pneumonia)",
    0: "🔴 Aortic enlargement",
    3: "🔴 Cardiomegaly",
    12: "🔴 Pneumothorax"
}

for idx, name in critical.items():
    preds = (all_probs[:, idx] > 0.3).astype(int)  # 0.3 threshold
    labels_bin = all_labels[:, idx].astype(int)
    
    tp = np.sum((preds == 1) & (labels_bin == 1))
    fp = np.sum((preds == 1) & (labels_bin == 0))
    fn = np.sum((preds == 0) & (labels_bin == 1))
    tn = np.sum((preds == 0) & (labels_bin == 0))
    
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    status = "✅" if recall >= 0.70 else "⚠️ " if recall >= 0.50 else "❌"
    
    print(f"{name}")
    print(f"   Recall: {recall*100:6.2f}% | Precision: {precision*100:6.2f}% | F1: {f1*100:6.2f}%")
    print(f"   Detected: {int(tp)}/{int(tp+fn)} cases {status}\n")

print("=" * 80)
print("CLINICAL ASSESSMENT")
print("=" * 80 + "\n")

pneumonia_preds = (all_probs[:, 4] > 0.3).astype(int)
pneumonia_labels = all_labels[:, 4].astype(int)
pneumonia_tp = np.sum((pneumonia_preds == 1) & (pneumonia_labels == 1))
pneumonia_fn = np.sum((pneumonia_preds == 0) & (pneumonia_labels == 1))
pneumonia_recall = pneumonia_tp / (pneumonia_tp + pneumonia_fn) if (pneumonia_tp + pneumonia_fn) > 0 else 0

if pneumonia_recall >= 0.85:
    print("✅ EXCELLENT for clinical use")
elif pneumonia_recall >= 0.75:
    print("✅ GOOD - Can be used for clinical screening with radiologist review")
elif pneumonia_recall >= 0.60:
    print("⚠️  MODERATE - Better than before, but still needs improvement")
else:
    print("❌ POOR - Not clinically viable")
