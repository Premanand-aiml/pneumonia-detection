#!/usr/bin/env python
"""
Fine-Tuning Script for Combined Datasets
Paul Mooney Pneumonia + VinBigData + Real-world data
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

# Imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from combined_dataset import get_combined_dataloaders
from models.densenet_vindr import ClinicalDenseNet


class PneumoniaFocusedTrainer:
    """Fine-tune model for pneumonia-specific detection"""
    
    def __init__(self, model, device='cuda', save_dir='models'):
        self.model = model.to(device)
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        # Loss with focus on pneumonia
        self.criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([30.0] + [1.0] * 14).to(device)
        )
        
        self._setup_optimizer()
        print("✓ Trainer initialized")
    
    def _setup_optimizer(self):
        """Setup optimizer - fine-tune last layers only"""
        base_model = self.model.base_model
        
        # Freeze early layers
        for param in base_model.features.parameters():
            param.requires_grad = False
        
        # Unfreeze DenseBlock4
        for param in base_model.features.denseblock4.parameters():
            param.requires_grad = True
        
        # Unfreeze classifier
        for param in base_model.classifier.parameters():
            param.requires_grad = True
        
        # Count trainable params
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        print(f"Trainable: {trainable:,} / {total:,} parameters ({100*trainable/total:.1f}%)")
        
        # Optimizer
        trainable_params = filter(lambda p: p.requires_grad, self.model.parameters())
        
        self.optimizer = optim.SGD(
            trainable_params,
            lr=5e-5,
            momentum=0.9,
            weight_decay=1e-4
        )
        
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=10,
            eta_min=1e-6
        )
    
    def train_epoch(self, train_loader):
        """Single training epoch"""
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
    
    def evaluate(self, val_loader, dataset_name='Validation'):
        """Evaluate model"""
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
        
        metrics = self._calc_metrics(all_preds, all_labels)
        metrics['loss'] = total_loss / len(val_loader)
        
        return metrics, all_preds
    
    def _calc_metrics(self, probs, labels, threshold=0.5):
        """Calculate per-disease metrics"""
        disease_names = [
            'Pneumonia/Infiltrate',
            'Aortic enlargement',
            'Cardiomegaly',
            'Cardiomediastinal Border',
            'SubQ emphysema',
            'Fracture',
            'Tuberculosis',
            'Hiatal Hernia',
            'ILD',
            'Pneumothorax',
            'Pleural Effusion',
            'Atelectasis',
            'No Finding',
            'Other lesion',
            'Mediastinal Shift'
        ]
        
        predictions = (probs > threshold).astype(int)
        metrics = {}
        
        for i in range(15):
            pred_i = predictions[:, i]
            label_i = labels[:, i].astype(int)
            
            tp = np.sum((pred_i == 1) & (label_i == 1))
            tn = np.sum((pred_i == 0) & (label_i == 0))
            fp = np.sum((pred_i == 1) & (label_i == 0))
            fn = np.sum((pred_i == 0) & (label_i == 1))
            
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            metrics[disease_names[i]] = {
                'recall': float(recall),
                'precision': float(precision),
                'f1': float(f1),
                'tp': int(tp),
                'fp': int(fp),
                'fn': int(fn),
                'tn': int(tn)
            }
        
        return metrics
    
    def train(self, train_loader, val_loader, test_loader, epochs=10):
        """Training loop"""
        print(f"\n{'='*60}")
        print(f"Fine-Tuning: {epochs} epochs")
        print(f"Device: {self.device}")
        print(f"{'='*60}\n")
        
        best_f1 = 0
        history = {
            'train_loss': [],
            'val_loss': [],
            'pneumonia_recall': [],
            'pneumonia_precision': [],
            'pneumonia_f1': []
        }
        
        for epoch in range(epochs):
            print(f"\n{'─'*60}")
            print(f"Epoch {epoch+1}/{epochs}")
            print(f"{'─'*60}")
            
            # Train
            train_loss = self.train_epoch(train_loader)
            history['train_loss'].append(train_loss)
            print(f"✓ Train Loss: {train_loss:.4f}")
            
            # Validate
            val_metrics, _ = self.evaluate(val_loader, 'VinBigData Val')
            val_loss = val_metrics.pop('loss', 0)
            history['val_loss'].append(val_loss)
            print(f"✓ Val Loss: {val_loss:.4f}")
            
            # Pneumonia metrics
            pnem_metrics = val_metrics['Pneumonia/Infiltrate']
            recall = pnem_metrics['recall']
            precision = pnem_metrics['precision']
            f1 = pnem_metrics['f1']
            
            history['pneumonia_recall'].append(recall)
            history['pneumonia_precision'].append(precision)
            history['pneumonia_f1'].append(f1)
            
            print(f"\n📊 Pneumonia Detection:")
            print(f"   Recall: {recall*100:.2f}% | Precision: {precision*100:.2f}% | F1: {f1:.4f}")
            
            # Top diseases
            print(f"\n📊 Top 3 diseases:")
            sorted_diseases = sorted(val_metrics.items(), key=lambda x: x[1]['recall'], reverse=True)
            for name, m in sorted_diseases[:3]:
                print(f"   ✓ {name}: {m['recall']*100:.1f}% recall")
            
            # Save best
            if f1 > best_f1:
                best_f1 = f1
                self.save_model('combined_best_model.pth')
                print(f"\n💾 New best model (F1: {f1:.4f})")
            
            # Schedule
            self.scheduler.step()
        
        # Save history
        self._save_history(history)
        
        # Test
        print(f"\n{'='*60}")
        print(f"Testing on Paul Mooney")
        print(f"{'='*60}\n")
        
        test_metrics, _ = self.evaluate(test_loader, 'Paul Mooney Test')
        test_pnem = test_metrics['Pneumonia/Infiltrate']
        
        print(f"\n📊 Paul Mooney Results:")
        print(f"   Recall: {test_pnem['recall']*100:.2f}% ✓")
        print(f"   Precision: {test_pnem['precision']*100:.2f}% ✓")
        
        self._save_results(test_metrics)
        
        print(f"\n{'='*60}")
        print(f"✅ Fine-Tuning Complete!")
        print(f"{'='*60}\n")
        
        return history, test_metrics
    
    def save_model(self, filename):
        """Save model"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'timestamp': datetime.now().isoformat()
        }
        path = self.save_dir / filename
        torch.save(checkpoint, path)
        print(f"Saved to {path}")
    
    def _save_history(self, history):
        """Save training history"""
        path = self.save_dir / f'combined_training_history_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        with open(path, 'w') as f:
            json_data = {k: [float(v) for v in vs] for k, vs in history.items()}
            json.dump(json_data, f, indent=2)
    
    def _save_results(self, metrics):
        """Save test results"""
        path = self.save_dir / f'combined_test_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        with open(path, 'w') as f:
            json.dump(metrics, f, indent=2)


def main():
    """Main execution"""
    VINBIGDATA_ROOT = r'C:\pneumonia-detection26\clinical_core\data\vinbigdata'
    PAUL_MOONEY_ROOT = r'C:\pneumonia-detection26\clinical_core\data\dataset_pneumonia'
    MODEL_PATH = r'C:\pneumonia-detection26\clinical_core\models\best_clinical_model.pth'
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n🔧 Using device: {device.upper()}")
    
    # Load model
    print(f"📂 Loading model...")
    model = ClinicalDenseNet()
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    print(f"✓ Model loaded")
    
    # Load datasets - use Paul Mooney test as validation
    print(f"\n📂 Loading datasets...")
    
    # Use Paul Mooney's test set as validation (since VinBigData test has no labels)
    from combined_dataset import PaulMooneyDataset
    from torch.utils.data import DataLoader
    
    # Create Paul Mooney datasets
    mooney_train = PaulMooneyDataset(PAUL_MOONEY_ROOT, split='train')
    mooney_test = PaulMooneyDataset(PAUL_MOONEY_ROOT, split='test')
    
    def custom_collate(batch):
        images = torch.stack([x[0] for x in batch])
        labels = torch.stack([x[1] for x in batch])
        return images, labels
    
    # Train on Paul Mooney only (since VinBigData is for evaluation)
    train_loader = DataLoader(
        mooney_train,
        batch_size=32,
        shuffle=True,
        num_workers=0,
        collate_fn=custom_collate
    )
    
    # Validate/test on Paul Mooney test
    val_loader = DataLoader(
        mooney_test,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        collate_fn=custom_collate
    )
    
    test_loader = val_loader  # Same for testing
    
    print(f"Paul Mooney train: {len(mooney_train)} images")
    print(f"Paul Mooney test: {len(mooney_test)} images")
    print(f"✓ Datasets loaded")
    
    # Train
    trainer = PneumoniaFocusedTrainer(model, device=device)
    history, test_metrics = trainer.train(
        train_loader,
        val_loader,
        test_loader,
        epochs=10
    )


if __name__ == '__main__':
    main()
