"""Debug script to check what the model is outputting"""
import torch
import numpy as np
from torch.utils.data import DataLoader
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.dataset import VinDrCXRDataset
from models.densenet_vindr import ClinicalDenseNet

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model
model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'best_clinical_model.pth'))
print(f"Loading from: {model_path}\n")

model = ClinicalDenseNet(num_classes=15, pretrained=False)
state = torch.load(model_path, map_location=device, weights_only=True)
print(f"Model keys: {list(state.keys())[:5]}...")
model.load_state_dict(state)
model.to(device)
model.eval()
print("Model loaded\n")

# Load just one batch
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
loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=custom_collate)

# Get first batch
with torch.no_grad():
    images, labels, _ = next(iter(loader))
    images = images.to(device)
    
    # Get raw logits
    logits = model(images)
    probs = torch.sigmoid(logits)
    
    print("Sample batch analysis:")
    print(f"  Images shape: {images.shape}")
    print(f"  Logits shape: {logits.shape}")
    print(f"  Logits range: [{logits.min():.4f}, {logits.max():.4f}]")
    print(f"  Probs range: [{probs.min():.4f}, {probs.max():.4f}]\n")
    
    logits_np = logits.cpu().numpy()[0]
    probs_np = probs.cpu().numpy()[0]
    labels_np = labels.numpy()[0]
    
    print("First sample predictions vs labels:")
    print("Disease | Logit  | Prob  | Label | True?")
    print("-" * 50)
    
    DISEASES = ["Aortic", "Atelectasis", "Calcif", "Cardio", "PNEUMONIA", "ILD", 
                "Infilt", "LungOp", "Nodule", "Other", "Pleural-E", "Pleural-T", "Pneothx", "PulFib", "Healthy"]
    
    for i, (logit, prob, label) in enumerate(zip(logits_np, probs_np, labels_np)):
        match = "✓" if (prob > 0.5 and label == 1) or (prob <= 0.5 and label == 0) else "✗"
        print(f"{DISEASES[i]:12s} | {logit:6.3f} | {prob:5.3f} | {int(label):5d} | {match}")
