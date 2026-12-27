"""
OPTION C: FOCAL LOSS TRAINING - PNEUMONIA RECALL EXPERIMENT
Purpose: Experiment with focal loss and class weights for pneumonia recall (research only)
Uses: Focal Loss + Aggressive Class Weights + 10 epochs retraining
Time: ~1 hour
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
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models')))

from dataset import VinDrCXRDataset
from densenet_vindr import ClinicalDenseNet

# Path configuration
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'vinbigdata'))
CSV_FILE = os.path.join(DATA_DIR, 'train.csv')
IMG_DIR = os.path.join(DATA_DIR, 'train')
MODEL_SAVE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'best_clinical_model.pth'))
CHECKPOINT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'latest_checkpoint.pth'))

# Enhanced Data Augmentation for medical robustness
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.95, 1.05)),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5)),  # Medical noise robustness
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance in medical imaging
    
    Equation: FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    
    Where:
    - alpha: weight for positive class (diseases)
    - gamma: focusing parameter (higher = focus on hard examples)
    - p_t: model's estimated probability
    
    Advantages:
    - Down-weights easy negatives (healthy cases that are obviously healthy)
    - Up-weights hard examples (subtle pneumonia signals)
    - More effective than class weighting alone for imbalance
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        """
        Args:
            logits: raw model outputs (batch_size, num_classes)
            targets: binary labels (batch_size, num_classes)
        
        Returns:
            focal loss value
        """
        # Convert logits to probabilities
        probs = torch.sigmoid(logits)
        
        # Calculate binary cross entropy
        bce = nn.functional.binary_cross_entropy(probs, targets, reduction='none')
        
        # Calculate PT (probability of true class)
        p_t = torch.where(targets == 1, probs, 1 - probs)
        
        # Calculate focal weight: (1 - p_t)^gamma
        focal_weight = (1 - p_t) ** self.gamma
        
        # For positive samples, multiply by alpha
        # For negative samples, multiply by (1 - alpha)
        alpha_weight = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        
        # Combine: focal_loss = -alpha * (1-p_t)^gamma * log(p_t)
        focal = alpha_weight * focal_weight * bce
        
        if self.reduction == 'mean':
            return focal.mean()
        elif self.reduction == 'sum':
            return focal.sum()
        else:
            return focal


class WeightedFocalLoss(nn.Module):
    """
    Focal Loss with per-disease class weights
    Combines focal loss with per-class weighting for maximum medical accuracy
    """
    def __init__(self, class_weights, alpha=0.25, gamma=2.0):
        super(WeightedFocalLoss, self).__init__()
        self.focal = FocalLoss(alpha=alpha, gamma=gamma, reduction='none')
        self.class_weights = class_weights

    def forward(self, logits, targets):
        focal_losses = self.focal(logits, targets)
        
        # Apply per-class weights
        weighted_focal = focal_losses * self.class_weights.unsqueeze(0)
        
        return weighted_focal.mean()


def custom_collate(batch):
    """Handle variable-length bounding boxes"""
    images = torch.stack([item[0] for item in batch])
    labels = torch.stack([item[1] for item in batch])
    bboxes = [item[2] for item in batch]
    return images, labels, bboxes


def train_focal_loss():
    print("=" * 100)
    print("FOCAL LOSS TRAINING - CLINICAL GRADE PNEUMONIA DETECTION (OPTION C)")
    print("=" * 100)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device}")
    if device.type == "cuda":
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")
    
    # Load dataset
    print("📊 Loading dataset...")
    try:
        full_dataset = VinDrCXRDataset(CSV_FILE, IMG_DIR, transform=train_transforms)
        print(f"   ✅ Loaded {len(full_dataset)} X-ray images")
    except Exception as e:
        print(f"   ❌ Dataset load error: {e}")
        return
    
    # Create train/val split
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=custom_collate, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, collate_fn=custom_collate, num_workers=0)
    
    print(f"   Train: {len(train_dataset)} | Val: {len(val_dataset)}\n")
    
    # Load model
    print("🧠 Loading model architecture...")
    model = ClinicalDenseNet(num_classes=15, pretrained=False)
    model = model.to(device)
    
    # Unfreeze all layers for fine-tuning
    for param in model.parameters():
        param.requires_grad = True
    print("   ✅ DenseNet121 unfrozen for full fine-tuning\n")
    
    # Check if checkpoint exists
    start_epoch = 0
    best_val_loss = float('inf')
    
    if os.path.exists(CHECKPOINT_PATH):
        print("💾 Loading from previous checkpoint...")
        try:
            checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            start_epoch = checkpoint['epoch']
            best_val_loss = checkpoint.get('best_val_loss', float('inf'))
            print(f"   ✅ Resumed from epoch {start_epoch}")
            print(f"   Best previous val loss: {best_val_loss:.4f}\n")
        except Exception as e:
            print(f"   ⚠️  Could not load checkpoint: {e}")
            print(f"   Starting fresh...\n")
    
    # FOCAL LOSS + CLASS WEIGHTS
    print("🎯 Setting up Focal Loss with class weights...")
    class_weights = torch.tensor([30.0]*14 + [0.1]).to(device)  # 30x for diseases, 0.1x for healthy
    criterion = WeightedFocalLoss(class_weights=class_weights, alpha=0.25, gamma=2.0)
    print("   ✅ Focal Loss configured")
    print(f"   Disease weight: 30.0 (penalize missing real diseases)")
    print(f"   Healthy weight: 0.1 (reduce reward for always guessing healthy)\n")
    
    # Optimizer: SGD with momentum (better than Adam for this problem)
    optimizer = optim.SGD(model.parameters(), lr=5e-5, momentum=0.9, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    
    print("🚀 Training Configuration:")
    print(f"   Optimizer: SGD (momentum=0.9)")
    print(f"   Learning Rate: 5e-5")
    print(f"   Scheduler: Cosine Annealing (T_max=10)")
    print(f"   Epochs: {start_epoch+1} to {start_epoch+10}")
    print(f"   Expected duration: ~1 hour\n")
    
    print("=" * 100)
    print("TRAINING START")
    print("=" * 100 + "\n")
    
    # Training loop
    for epoch in range(start_epoch, start_epoch + 10):  # Train 10 MORE epochs from current checkpoint
        # TRAINING PHASE
        model.train()
        train_loss = 0
        train_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{start_epoch+10} [TRAIN]")
        for images, labels, _ in pbar:
            images = images.to(device)
            labels = labels.float().to(device)
            
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            train_batches += 1
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_train_loss = train_loss / train_batches
        
        # VALIDATION PHASE
        model.eval()
        val_loss = 0
        val_batches = 0
        all_probs = []
        all_labels = []
        
        pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{start_epoch+10} [VAL]")
        with torch.no_grad():
            for images, labels, _ in pbar:
                images = images.to(device)
                labels = labels.float().to(device)
                
                logits = model(images)
                loss = criterion(logits, labels)
                
                val_loss += loss.item()
                val_batches += 1
                
                # Store for metrics
                probs = torch.sigmoid(logits).cpu().numpy()
                all_probs.append(probs)
                all_labels.append(labels.cpu().numpy())
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_val_loss = val_loss / val_batches
        
        # Calculate pneumonia recall (most important metric)
        all_probs = np.concatenate(all_probs, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        
        pneumonia_idx = 4
        preds = (all_probs[:, pneumonia_idx] > 0.5).astype(int)
        labels_bin = all_labels[:, pneumonia_idx].astype(int)
        
        tp = np.sum((preds == 1) & (labels_bin == 1))
        fn = np.sum((preds == 0) & (labels_bin == 1))
        fp = np.sum((preds == 1) & (labels_bin == 0))
        
        pneumonia_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        pneumonia_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        
        # Print metrics
        print(f"\n📊 Epoch {epoch+1}/{start_epoch+10} Summary:")
        print(f"   Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        print(f"   🔴 Pneumonia Recall: {pneumonia_recall*100:.2f}% (target: 75%+)")
        print(f"   🔴 Pneumonia Precision: {pneumonia_precision*100:.2f}% (target: 70%+)")
        print(f"      Detected: {int(tp)}/{int(tp+fn)} cases")
        
        # Save checkpoint every epoch
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_loss': best_val_loss,
            'pneumonia_recall': pneumonia_recall
        }, CHECKPOINT_PATH)
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"   ✅ Best model saved (val_loss: {avg_val_loss:.4f})")
        
        # Check if target achieved
        if pneumonia_recall >= 0.75:
            print(f"\n🎉 TARGET ACHIEVED! Pneumonia recall: {pneumonia_recall*100:.2f}% >= 75%")
            if pneumonia_recall >= 0.85:
                print("   High validation recall reached (research metric; not clinical readiness).")
                break
        
        scheduler.step()
    
    print("\n" + "=" * 100)
    print("✅ FOCAL LOSS TRAINING COMPLETE")
    print("=" * 100)
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Final evaluation
    print("📈 FINAL EVALUATION ON VALIDATION SET\n")
    
    model.load_state_dict(torch.load(MODEL_SAVE_PATH))
    model.eval()
    
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels, _ in tqdm(val_loader, desc="Final Evaluation"):
            images = images.to(device)
            logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())
    
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    
    # Check all critical diseases
    critical_diseases = {
        4: "Consolidation (Pneumonia)",
        0: "Aortic enlargement",
        3: "Cardiomegaly",
        12: "Pneumothorax"
    }
    
    print("🔴 CRITICAL DISEASES PERFORMANCE:\n")
    for idx, name in critical_diseases.items():
        preds = (all_probs[:, idx] > 0.5).astype(int)
        labels_bin = all_labels[:, idx].astype(int)
        
        tp = np.sum((preds == 1) & (labels_bin == 1))
        fn = np.sum((preds == 0) & (labels_bin == 1))
        fp = np.sum((preds == 1) & (labels_bin == 0))
        
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        
        status = "✅" if recall >= 0.70 else "⚠️ " if recall >= 0.50 else "❌"
        print(f"   {status} {name}")
        print(f"      Recall: {recall*100:.2f}% | Precision: {precision*100:.2f}%\n")
    
    # Clinical readiness
    pneumonia_recall = np.sum((all_probs[:, 4] > 0.5) & (all_labels[:, 4] == 1)) / np.sum(all_labels[:, 4] == 1) if np.sum(all_labels[:, 4] == 1) > 0 else 0
    
    print("\n" + "=" * 100)
    print("🏥 RESEARCH METRIC SUMMARY (NOT CLINICAL READINESS)")
    print("=" * 100 + "\n")
    
    if pneumonia_recall >= 0.85:
        print("✅ EXCELLENT: High validation recall (research metric only)")
        print("   - Validation recall >= 85% (research metric)")
        print("   - Not for clinical use; requires external validation")
        print("   - Not a medical device\n")
    elif pneumonia_recall >= 0.75:
        print("✅ GOOD: Validation recall >= 75% (research metric only)")
        print("   - Validation recall >= 75% (research metric)")
        print("   - Not for clinical use; requires external validation")
        print("   - Not a medical device\n")
    elif pneumonia_recall >= 0.60:
        print("⚠️  MODERATE: Model needs further improvement")
        print("   - Detects 60%+ but misses significant cases")
        print("   - Can be used for research only")
        print("   - Requires more optimization\n")
    else:
        print("❌ POOR: Model needs significant improvement")
        print("   - Recall still <60%")
        print("   - Not suitable for clinical use\n")
    
    print("📋 Next Steps:")
    print("   1. Run src/evaluate.py for full per-disease metrics")
    print("   2. If recall >= 75%, proceed to clinical validation")
    print("   3. Test on external hospital dataset")
    print("   4. Conduct radiologist concordance study\n")


if __name__ == "__main__":
    train_focal_loss()
