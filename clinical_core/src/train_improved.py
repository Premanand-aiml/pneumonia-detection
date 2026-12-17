"""
IMPROVED TRAINING SCRIPT - FIX FOR HEALTHY BIAS
Uses aggressive class weighting to eliminate the healthy bias
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from tqdm import tqdm
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models')))

from dataset import VinDrCXRDataset
from densenet_vindr import ClinicalDenseNet

# Path configuration
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'vinbigdata'))
CSV_FILE = os.path.join(DATA_DIR, 'train.csv')
IMG_DIR = os.path.join(DATA_DIR, 'train')
MODEL_SAVE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'best_clinical_model.pth'))

# Clinical Data Augmentation
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def custom_collate(batch):
    """Handle variable-length bounding boxes"""
    images = torch.stack([item[0] for item in batch])
    labels = torch.stack([item[1] for item in batch])
    bboxes = [item[2] for item in batch]
    return images, labels, bboxes

def train_model_improved():
    print("=" * 80)
    print("IMPROVED TRAINING - HEALTHY BIAS FIX")
    print("=" * 80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")
    
    # Load dataset
    try:
        full_dataset = VinDrCXRDataset(CSV_FILE, IMG_DIR, transform=train_transforms)
    except Exception as e:
        print(f"Dataset load error: {e}")
        return
    
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=custom_collate)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, collate_fn=custom_collate)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}\n")
    
    # Load model
    model = ClinicalDenseNet(num_classes=15, pretrained=True)
    model = model.to(device)
    
    # Unfreeze all layers
    for param in model.parameters():
        param.requires_grad = True
    
    # IMPROVED CLASS WEIGHTS - Much more aggressive!
    # Penalize False Negatives (missed diseases) FAR MORE than False Positives
    # Weight ratio: 30x for diseases, 0.1x for "healthy"
    class_weights = torch.tensor([30.0]*14 + [0.1]).to(device)
    
    # Use BCEWithLogitsLoss with pos_weight for multi-label imbalance
    criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)
    
    # Use SGD with momentum instead of Adam - better for convergence
    optimizer = optim.SGD(model.parameters(), lr=5e-5, momentum=0.9, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    
    epochs = 50
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0
    
    print("Starting training with aggressive class weighting...\n")
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0
        
        for images, labels, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} Train"):
            images, labels = images.to(device), labels.float().to(device)
            
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation phase
        model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for images, labels, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} Val"):
                images, labels = images.to(device), labels.float().to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"   ✅ Best model saved (val_loss: {val_loss:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n⚠️  Early stopping at epoch {epoch+1}")
                break
        
        scheduler.step()
    
    print("\n✅ Training complete!")
    print(f"Best model saved to: {MODEL_SAVE_PATH}")
    
    # Run immediate evaluation
    print("\n" + "="*80)
    print("IMMEDIATE EVALUATION")
    print("="*80 + "\n")
    
    model.load_state_dict(torch.load(MODEL_SAVE_PATH))
    model.eval()
    
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels, _ in tqdm(val_loader, desc="Evaluating"):
            images = images.to(device)
            logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())
    
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    
    # Check pneumonia recall
    pneumonia_idx = 4
    preds = (all_probs[:, pneumonia_idx] > 0.5).astype(int)
    labels_bin = all_labels[:, pneumonia_idx].astype(int)
    
    tp = np.sum((preds == 1) & (labels_bin == 1))
    fn = np.sum((preds == 0) & (labels_bin == 1))
    
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    print(f"Pneumonia Detection Recall: {recall*100:.2f}%")
    print(f"Detected: {int(tp)}/{int(tp+fn)} cases")
    
    if recall >= 0.70:
        print("✅ Good! Model is detecting pneumonia")
    else:
        print("❌ Still needs refinement. Consider:")
        print("   - More aggressive pos_weight")
        print("   - Lower classification threshold (e.g., 0.3 instead of 0.5)")
        print("   - Focal loss instead of BCE")

if __name__ == "__main__":
    train_model_improved()
