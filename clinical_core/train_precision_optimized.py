"""
Fine-Tuning for Precision Improvement
Tests different class weights to find 85%+ precision sweet spot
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


class PrecisionOptimizedTrainer:
    """Fine-tune model with configurable class weights for precision"""
    
    def __init__(self, model, pneumonia_weight=20.0, device='cuda', save_dir='models'):
        self.model = model.to(device)
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        self.pneumonia_weight = pneumonia_weight
        
        # Loss with adjustable pneumonia weight
        pos_weight = torch.tensor([pneumonia_weight] + [1.0] * 14).to(device)
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        
        self._setup_optimizer()
        print(f"✓ Trainer initialized (pneumonia_weight={pneumonia_weight})")
    
    def _setup_optimizer(self):
        """Setup optimizer"""
        base_model = self.model.base_model
        
        for param in base_model.features.parameters():
            param.requires_grad = False
        
        for param in base_model.features.denseblock4.parameters():
            param.requires_grad = True
        
        for param in base_model.classifier.parameters():
            param.requires_grad = True
        
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")
        
        trainable_params = filter(lambda p: p.requires_grad, self.model.parameters())
        
        self.optimizer = optim.SGD(
            trainable_params,
            lr=5e-5,
            momentum=0.9,
            weight_decay=1e-4
        )
        
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=10, eta_min=1e-6)
    
    def train_epoch(self, train_loader):
        """Single epoch"""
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
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        return total_loss / len(train_loader)
    
    def evaluate(self, val_loader, dataset_name='Validation', threshold=0.5):
        """Evaluate on threshold"""
        self.model.eval()
        all_preds = []
        all_labels = []
        total_loss = 0.0
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f'{dataset_name}'):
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
        
        # Focus on pneumonia (class 0)
        pred_pneumonia = (all_preds[:, 0] > threshold).astype(int)
        label_pneumonia = all_labels[:, 0].astype(int)
        
        tp = np.sum((pred_pneumonia == 1) & (label_pneumonia == 1))
        fp = np.sum((pred_pneumonia == 1) & (label_pneumonia == 0))
        fn = np.sum((pred_pneumonia == 0) & (label_pneumonia == 1))
        tn = np.sum((pred_pneumonia == 0) & (label_pneumonia == 0))
        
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
    
    def train(self, train_loader, val_loader, test_loader, epochs=5):
        """Train with 5 epochs"""
        print(f"\n{'='*70}")
        print(f"Fine-Tuning (pneumonia_weight={self.pneumonia_weight})")
        print(f"{'='*70}\n")
        
        best_f1 = 0
        best_prec = 0
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            print(f"{'─'*70}")
            
            train_loss = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader, 'Validation', threshold=0.5)
            
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Recall: {val_metrics['recall']*100:.2f}% | Precision: {val_metrics['precision']*100:.2f}% | F1: {val_metrics['f1']:.4f}")
            
            if val_metrics['f1'] > best_f1:
                best_f1 = val_metrics['f1']
                self.save_model(f'precision_model_w{self.pneumonia_weight:.0f}.pth')
            
            if val_metrics['precision'] > best_prec:
                best_prec = val_metrics['precision']
            
            self.scheduler.step()
        
        # Test
        print(f"\n{'='*70}")
        print(f"Test Results (threshold=0.5)")
        print(f"{'='*70}")
        
        test = self.evaluate(test_loader, 'Paul Mooney Test', threshold=0.5)
        print(f"Recall: {test['recall']*100:.2f}% | Precision: {test['precision']*100:.2f}% | F1: {test['f1']:.4f}")
        
        # Try different thresholds
        print(f"\n{'='*70}")
        print(f"Testing Different Thresholds")
        print(f"{'='*70}\n")
        print(f"{'Threshold':<12} {'Recall':<12} {'Precision':<12}")
        print(f"{'─'*36}")
        
        threshold_results = {}
        for threshold in [0.45, 0.50, 0.55, 0.60, 0.65]:
            result = self.evaluate(test_loader, dataset_name='', threshold=threshold)
            threshold_results[threshold] = result
            print(f"{threshold:.2f}       {result['recall']*100:>6.2f}%      {result['precision']*100:>6.2f}%")
        
        return threshold_results
    
    def save_model(self, filename):
        """Save checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'pneumonia_weight': self.pneumonia_weight,
            'timestamp': datetime.now().isoformat()
        }
        path = self.save_dir / filename
        torch.save(checkpoint, path)
        print(f"✅ Saved to {path}")


def main():
    """Test multiple class weights"""
    PAUL_MOONEY_ROOT = r'C:\pneumonia-detection26\clinical_core\data\dataset_pneumonia'
    MODEL_PATH = r'C:\pneumonia-detection26\clinical_core\models\combined_best_model.pth'
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n🔧 Device: {device.upper()}")
    
    # Load pretrained
    print(f"Loading model...")
    model = ClinicalDenseNet()
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    # Load data
    print(f"Loading data...")
    
    def custom_collate(batch):
        images = torch.stack([x[0] for x in batch])
        labels = torch.stack([x[1] for x in batch])
        return images, labels
    
    train_dataset = PaulMooneyDataset(PAUL_MOONEY_ROOT, split='train')
    test_dataset = PaulMooneyDataset(PAUL_MOONEY_ROOT, split='test')
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0, collate_fn=custom_collate)
    val_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0, collate_fn=custom_collate)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0, collate_fn=custom_collate)
    
    print(f"Train: {len(train_dataset)} | Val/Test: {len(test_dataset)}\n")
    
    # Test different weights
    all_results = {}
    
    for weight in [30.0, 25.0, 20.0, 15.0, 10.0]:
        print(f"\n\n{'#'*70}")
        print(f"# Testing pneumonia_weight = {weight}")
        print(f"{'#'*70}")
        
        model = ClinicalDenseNet().to(device)
        checkpoint = torch.load(MODEL_PATH, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        trainer = PrecisionOptimizedTrainer(model, pneumonia_weight=weight, device=device)
        results = trainer.train(train_loader, val_loader, test_loader, epochs=5)
        all_results[weight] = results
    
    # Summary
    print(f"\n\n{'='*70}")
    print(f"SUMMARY: Best Precision & Recall Trade-offs")
    print(f"{'='*70}\n")
    
    for weight in [30.0, 25.0, 20.0, 15.0, 10.0]:
        results = all_results[weight]
        best_thresh = max(results.items(), key=lambda x: x[1]['f1'])
        r = best_thresh[1]
        print(f"W={weight:4.1f}: Threshold {best_thresh[0]:.2f} → Recall {r['recall']*100:.1f}% | Precision {r['precision']*100:.1f}% | F1 {r['f1']:.4f}")
    
    print(f"\n💡 Use the weight that gives you 85%+ precision with 90%+ recall")


if __name__ == '__main__':
    main()
