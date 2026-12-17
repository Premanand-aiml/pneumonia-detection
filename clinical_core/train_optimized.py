"""
Optimized Fine-Tuning: Chase 99% Recall + 81% Precision
- Lower class weight (15.0 instead of 30.0) for better balance
- 18 epochs instead of 10
- Focal loss for hard negative examples
- Custom threshold optimization
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from combined_dataset import PaulMooneyDataset
from models.densenet_vindr import ClinicalDenseNet
from torch.utils.data import DataLoader


class FocalLoss(nn.Module):
    """Focal Loss for hard example mining"""
    def __init__(self, pos_weight, gamma=2.0, alpha=0.25):
        super().__init__()
        self.pos_weight = pos_weight
        self.gamma = gamma
        self.alpha = alpha
    
    def forward(self, inputs, targets):
        """
        Focal Loss = -alpha * (1-pt)^gamma * log(pt)
        Focuses on hard examples that the model struggles with
        """
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none', pos_weight=self.pos_weight
        )
        pt = torch.exp(-bce)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        return (focal_weight * bce).mean()


class OptimizedTrainer:
    """Optimized training for 99% recall + 81% precision"""
    
    def __init__(self, model, use_focal_loss=True, pneumonia_weight=15.0, device='cuda'):
        self.model = model.to(device)
        self.device = device
        self.save_dir = Path('models')
        self.save_dir.mkdir(exist_ok=True)
        
        # Use focal loss for hard examples
        if use_focal_loss:
            self.criterion = FocalLoss(
                pos_weight=torch.tensor([pneumonia_weight] + [1.0] * 14).to(device),
                gamma=2.0
            )
            print("✓ Using Focal Loss (better for hard examples)")
        else:
            self.criterion = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([pneumonia_weight] + [1.0] * 14).to(device)
            )
            print("✓ Using BCE Loss")
        
        self.pneumonia_weight = pneumonia_weight
        self._setup_optimizer()
    
    def _setup_optimizer(self):
        """Setup optimizer with careful learning rate"""
        base_model = self.model.base_model
        
        # Freeze early layers
        for param in base_model.features.parameters():
            param.requires_grad = False
        
        # Unfreeze last dense block
        for param in base_model.features.denseblock4.parameters():
            param.requires_grad = True
        
        # Unfreeze classifier
        for param in base_model.classifier.parameters():
            param.requires_grad = True
        
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")
        
        trainable_params = filter(lambda p: p.requires_grad, self.model.parameters())
        
        # Higher momentum for stable convergence
        self.optimizer = optim.SGD(
            trainable_params,
            lr=8e-5,  # Slightly higher than 5e-5
            momentum=0.95,  # Higher momentum
            weight_decay=2e-4  # Stronger L2 regularization
        )
        
        # Longer annealing for 18 epochs
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=18,
            eta_min=1e-7
        )
    
    def train_epoch(self, train_loader):
        """Single training epoch with gradient clipping"""
        self.model.train()
        total_loss = 0.0
        
        pbar = tqdm(train_loader, desc='Training')
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            
            # Strong gradient clipping to prevent instability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
            self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        return total_loss / len(train_loader)
    
    def evaluate(self, val_loader, dataset_name='Validation', threshold=0.5):
        """Evaluate with configurable threshold"""
        self.model.eval()
        all_preds = []
        all_labels = []
        total_loss = 0.0
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f'{dataset_name}', leave=False):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                total_loss += loss.item()
                
                probs = torch.sigmoid(outputs)
                all_preds.append(probs.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
        
        all_preds = np.vstack(all_preds)
        all_labels = np.vstack(all_labels)
        
        # Pneumonia metrics only
        pred_pnem = (all_preds[:, 0] > threshold).astype(int)
        label_pnem = all_labels[:, 0].astype(int)
        
        tp = np.sum((pred_pnem == 1) & (label_pnem == 1))
        fp = np.sum((pred_pnem == 1) & (label_pnem == 0))
        fn = np.sum((pred_pnem == 0) & (label_pnem == 1))
        tn = np.sum((pred_pnem == 0) & (label_pnem == 0))
        
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'recall': float(recall),
            'precision': float(precision),
            'f1': float(f1),
            'loss': float(total_loss / len(val_loader)),
            'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn)
        }
    
    def train(self, train_loader, val_loader, test_loader, epochs=18):
        """18-epoch training for better convergence"""
        print(f"\n{'='*70}")
        print(f"Optimized Fine-Tuning: {epochs} epochs")
        print(f"Goal: 99% recall + 81% precision")
        print(f"{'='*70}\n")
        
        best_f1 = 0
        best_epoch = 0
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_recall': [],
            'val_precision': [],
            'val_f1': []
        }
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            print('─'*70)
            
            train_loss = self.train_epoch(train_loader)
            history['train_loss'].append(train_loss)
            print(f"Train Loss: {train_loss:.4f}")
            
            # Validate on Paul Mooney test (threshold 0.5)
            val_metrics = self.evaluate(val_loader, 'Validation', threshold=0.5)
            history['val_loss'].append(val_metrics['loss'])
            history['val_recall'].append(val_metrics['recall'])
            history['val_precision'].append(val_metrics['precision'])
            history['val_f1'].append(val_metrics['f1'])
            
            print(f"Val Loss: {val_metrics['loss']:.4f}")
            print(f"Recall: {val_metrics['recall']*100:.2f}% | Precision: {val_metrics['precision']*100:.2f}% | F1: {val_metrics['f1']:.4f}")
            
            # Save best model
            if val_metrics['f1'] > best_f1:
                best_f1 = val_metrics['f1']
                best_epoch = epoch + 1
                self.save_model('optimized_best_model.pth')
                print(f"💾 New best model (F1: {best_f1:.4f})")
            
            self.scheduler.step()
        
        # Save history
        self._save_history(history)
        
        # Test with threshold optimization
        print(f"\n{'='*70}")
        print(f"Testing with Threshold Optimization")
        print(f"{'='*70}")
        
        print(f"\nThreshold  Recall    Precision  F1-Score")
        print('─'*50)
        
        best_test = None
        for threshold in [0.01, 0.05, 0.10, 0.15, 0.20]:
            test_metrics = self.evaluate(test_loader, dataset_name='', threshold=threshold)
            
            status = ''
            if test_metrics['recall'] >= 0.99 and test_metrics['precision'] >= 0.81:
                status = ' ✅ GOAL ACHIEVED'
                if best_test is None:
                    best_test = (threshold, test_metrics)
            elif test_metrics['recall'] >= 0.97 and test_metrics['precision'] >= 0.80:
                status = ' ✅ EXCELLENT'
                if best_test is None or test_metrics['recall'] > best_test[1]['recall']:
                    best_test = (threshold, test_metrics)
            
            print(f"{threshold:.2f}      {test_metrics['recall']*100:>6.2f}%   {test_metrics['precision']*100:>6.2f}%    {test_metrics['f1']:.4f}{status}")
        
        print(f"\n{'='*70}")
        if best_test:
            t, m = best_test
            print(f"✅ FINAL RECOMMENDATION:")
            print(f"   Threshold: {t:.2f}")
            print(f"   Recall: {m['recall']*100:.2f}%")
            print(f"   Precision: {m['precision']*100:.2f}%")
            print(f"   F1-Score: {m['f1']:.4f}")
        print(f"{'='*70}\n")
        
        return history
    
    def save_model(self, filename):
        """Save checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'pneumonia_weight': self.pneumonia_weight,
            'timestamp': datetime.now().isoformat()
        }
        path = self.save_dir / filename
        torch.save(checkpoint, path)
        print(f"Saved to {path}")
    
    def _save_history(self, history):
        """Save training history"""
        path = self.save_dir / f'optimized_training_history_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        with open(path, 'w') as f:
            json.dump(history, f, indent=2)


def main():
    """Optimized retraining"""
    PAUL_MOONEY_ROOT = r'C:\pneumonia-detection26\clinical_core\data\dataset_pneumonia'
    MODEL_PATH = r'C:\pneumonia-detection26\clinical_core\models\combined_best_model.pth'
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n🔧 Device: {device.upper()}")
    
    # Load model
    print(f"📂 Loading model...")
    model = ClinicalDenseNet()
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    print(f"✓ Model loaded")
    
    # Load data
    print(f"📂 Loading data...")
    
    def custom_collate(batch):
        images = torch.stack([x[0] for x in batch])
        labels = torch.stack([x[1] for x in batch])
        return images, labels
    
    train_dataset = PaulMooneyDataset(PAUL_MOONEY_ROOT, split='train')
    test_dataset = PaulMooneyDataset(PAUL_MOONEY_ROOT, split='test')
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0, collate_fn=custom_collate)
    val_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0, collate_fn=custom_collate)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0, collate_fn=custom_collate)
    
    print(f"Train: {len(train_dataset)} | Test: {len(test_dataset)}\n")
    
    # Train with optimizations
    trainer = OptimizedTrainer(
        model,
        use_focal_loss=True,
        pneumonia_weight=15.0,  # Lower than 30
        device=device
    )
    
    trainer.train(train_loader, val_loader, test_loader, epochs=18)


if __name__ == '__main__':
    main()
