#!/usr/bin/env python
"""
Simple wrapper to run fine-tuning from clinical_core directory
"""
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Now import after path is set
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path
from datetime import datetime

from combined_dataset import get_combined_dataloaders

# Import from models
sys.path.insert(0, os.path.dirname(__file__))
from models.densenet_vindr import ClinicalDenseNet


class PneumoniaFocusedTrainer:
    """Fine-tune for pneumonia-specific detection"""
    
    def __init__(self, model, device='cuda', save_dir='models'):
        self.model = model.to(device)
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        # Loss function with focus on pneumonia (disease_id=0)
        self.criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([30.0] + [1.0] * 14).to(device)
        )
        
        # Optimizer: fine-tune last layers only
        self._setup_optimizer()
    
    def _setup_optimizer(self):
        """Set up optimizer for fine-tuning (freeze early layers)"""
        # Access the base_model inside ClinicalDenseNet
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
        
        # Get trainable parameters
        trainable_params = filter(lambda p: p.requires_grad, self.model.parameters())
        
        self.optimizer = optim.SGD(
            trainable_params,
            lr=5e-5,
            momentum=0.9,
            weight_decay=1e-4
        )
        
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=10,  # 10 epochs
            eta_min=1e-6
        )
    
    def train_epoch(self, train_loader):
        """Single training epoch"""
        self.model.train()
        total_loss = 0.0
        
        progress_bar = tqdm(train_loader, desc='Training')
        for images, labels in progress_bar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        avg_loss = total_loss / len(train_loader)
        return avg_loss
    
    def evaluate(self, val_loader, dataset_name='Validation'):
        """Evaluate model"""
        self.model.eval()
        all_preds = []
        all_labels = []
        total_loss = 0.0
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f'{dataset_name} Eval'):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                total_loss += loss.item()
                
                # Get probabilities
                probs = torch.sigmoid(outputs)
                all_preds.append(probs.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
        
        # Calculate metrics
        all_preds = np.vstack(all_preds)
        all_labels = np.vstack(all_labels)
        
        metrics = self._calculate_metrics(all_preds, all_labels)
        metrics['loss'] = total_loss / len(val_loader)
        
        return metrics, all_preds
    
    def _calculate_metrics(self, probs, labels, threshold=0.5):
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
                'recall': recall,
                'precision': precision,
                'f1': f1,
                'tp': int(tp),
                'fp': int(fp),
                'fn': int(fn),
                'tn': int(tn)
            }
        
        return metrics
    
    def train(self, train_loader, val_loader, test_loader, epochs=10):
        """Complete training loop"""
        print(f"\n{'='*60}")
        print(f"Starting Fine-Tuning: {epochs} epochs")
        print(f"Device: {self.device}")
        print(f"{'='*60}\n")
        
        best_pneumonia_f1 = 0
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
            
            # Training
            train_loss = self.train_epoch(train_loader)
            history['train_loss'].append(train_loss)
            print(f"✓ Train Loss: {train_loss:.4f}")
            
            # Validation
            val_metrics, _ = self.evaluate(val_loader, 'VinBigData Val')
            val_loss = val_metrics.pop('loss', 0)
            history['val_loss'].append(val_loss)
            print(f"✓ Val Loss: {val_loss:.4f}")
            
            # Pneumonia metrics
            pneumonia_recall = val_metrics['Pneumonia/Infiltrate']['recall']
            pneumonia_precision = val_metrics['Pneumonia/Infiltrate']['precision']
            pneumonia_f1 = val_metrics['Pneumonia/Infiltrate']['f1']
            
            history['pneumonia_recall'].append(pneumonia_recall)
            history['pneumonia_precision'].append(pneumonia_precision)
            history['pneumonia_f1'].append(pneumonia_f1)
            
            print(f"\n📊 Pneumonia Detection (VinBigData Val):")
            print(f"   Recall: {pneumonia_recall*100:.2f}% | Precision: {pneumonia_precision*100:.2f}% | F1: {pneumonia_f1:.4f}")
            
            # Top diseases
            print(f"\n📊 Top 3 diseases by recall:")
            sorted_diseases = sorted(
                val_metrics.items(),
                key=lambda x: x[1]['recall'],
                reverse=True
            )
            for name, mets in sorted_diseases[:3]:
                print(f"   ✓ {name}: Recall {mets['recall']*100:.2f}% | Precision {mets['precision']*100:.2f}%")
            
            # Save best model
            if pneumonia_f1 > best_pneumonia_f1:
                best_pneumonia_f1 = pneumonia_f1
                self.save_model(f'combined_best_model.pth')
                print(f"\n💾 Saved best model (Pneumonia F1: {pneumonia_f1:.4f})")
            
            # Learning rate schedule
            self.scheduler.step()
        
        # Save final history
        self._save_history(history)
        
        # Test on Paul Mooney
        print(f"\n{'='*60}")
        print(f"Testing on Paul Mooney Pneumonia Dataset")
        print(f"{'='*60}\n")
        
        test_metrics, test_preds = self.evaluate(test_loader, 'Paul Mooney Test')
        pneumonia_test_recall = test_metrics['Pneumonia/Infiltrate']['recall']
        pneumonia_test_precision = test_metrics['Pneumonia/Infiltrate']['precision']
        
        print(f"\n📊 Paul Mooney Test Results:")
        print(f"   Pneumonia Recall: {pneumonia_test_recall*100:.2f}% ✓")
        print(f"   Pneumonia Precision: {pneumonia_test_precision*100:.2f}% ✓")
        
        # Save test results
        self._save_test_results(test_metrics)
        
        print(f"\n{'='*60}")
        print(f"Fine-Tuning Complete!")
        print(f"{'='*60}\n")
        
        return history, test_metrics
    
    def save_model(self, filename):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'timestamp': datetime.now().isoformat()
        }
        path = self.save_dir / filename
        torch.save(checkpoint, path)
        print(f"Model saved to {path}")
    
    def _save_history(self, history):
        """Save training history"""
        path = self.save_dir / f'combined_training_history_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        with open(path, 'w') as f:
            json_history = {k: [float(v) for v in vs] for k, vs in history.items()}
            json.dump(json_history, f, indent=2)
    
    def _save_test_results(self, metrics):
        """Save test results"""
        path = self.save_dir / f'combined_test_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        
        def convert_to_native(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.floating)):
                return float(obj) if isinstance(obj, np.floating) else int(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_native(v) for k, v in obj.items()}
            return obj
        
        metrics_native = convert_to_native(metrics)
        
        with open(path, 'w') as f:
            json.dump(metrics_native, f, indent=2)


def main():
    """Main fine-tuning execution"""
    # Paths
    VINBIGDATA_ROOT = r'C:\pneumonia-detection26\clinical_core\data\vinbigdata'
    PAUL_MOONEY_ROOT = r'C:\pneumonia-detection26\clinical_core\data\dataset_pneumonia'
    MODEL_PATH = r'C:\pneumonia-detection26\clinical_core\models\best_clinical_model.pth'
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n🔧 Using device: {device}")
    
    # Load model
    print(f"📂 Loading model from {MODEL_PATH}")
    model = ClinicalDenseNet()
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    
    # Try both checkpoint formats
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        # Direct state dict
        model.load_state_dict(checkpoint)
    
    # Load data
    print(f"\n📂 Loading datasets...")
    train_loader, val_loader, test_loader = get_combined_dataloaders(
        vinbigdata_path=VINBIGDATA_ROOT,
        paul_mooney_path=PAUL_MOONEY_ROOT,
        batch_size=32,
        weights=[0.6, 0.4]  # 60% VinBigData, 40% Paul Mooney
    )
    
    # Create trainer
    trainer = PneumoniaFocusedTrainer(model, device=device)
    
    # Train
    history, test_metrics = trainer.train(
        train_loader,
        val_loader,
        test_loader,
        epochs=10
    )


if __name__ == '__main__':
    main()
