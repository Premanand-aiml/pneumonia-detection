"""
Threshold Optimization: Find best threshold for precision-recall trade-off
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from combined_dataset import PaulMooneyDataset
from torch.utils.data import DataLoader
from models.densenet_vindr import ClinicalDenseNet


def evaluate_threshold(model, test_loader, threshold=0.5, device='cuda'):
    """Evaluate model at specific threshold"""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=f'Threshold {threshold:.2f}', leave=False):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            probs = torch.sigmoid(outputs)
            
            all_preds.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    
    # Calculate pneumonia metrics (class 0)
    pred_pneumonia = (all_preds[:, 0] > threshold).astype(int)
    label_pneumonia = all_labels[:, 0].astype(int)
    
    tp = np.sum((pred_pneumonia == 1) & (label_pneumonia == 1))
    fp = np.sum((pred_pneumonia == 1) & (label_pneumonia == 0))
    fn = np.sum((pred_pneumonia == 0) & (label_pneumonia == 1))
    tn = np.sum((pred_pneumonia == 0) & (label_pneumonia == 0))
    
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return {
        'threshold': threshold,
        'recall': recall,
        'precision': precision,
        'f1': f1,
        'specificity': specificity,
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'tn': int(tn)
    }


def main():
    """Find optimal threshold"""
    MODEL_PATH = r'C:\pneumonia-detection26\clinical_core\models\combined_best_model.pth'
    PAUL_MOONEY_ROOT = r'C:\pneumonia-detection26\clinical_core\data\dataset_pneumonia'
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n🔧 Device: {device.upper()}")
    
    # Load model
    print(f"📂 Loading model...")
    model = ClinicalDenseNet().to(device)
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    # Load test data
    print(f"📂 Loading test data...")
    test_dataset = PaulMooneyDataset(PAUL_MOONEY_ROOT, split='test')
    
    def custom_collate(batch):
        images = torch.stack([x[0] for x in batch])
        labels = torch.stack([x[1] for x in batch])
        return images, labels
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        collate_fn=custom_collate
    )
    
    print(f"Test samples: {len(test_dataset)}\n")
    
    # Test different thresholds
    print(f"{'Threshold':<12} {'Recall':<12} {'Precision':<12} {'F1-Score':<12} {'Specificity':<12}")
    print(f"{'─'*60}")
    
    results = []
    for threshold in np.arange(0.3, 0.8, 0.05):
        metrics = evaluate_threshold(model, test_loader, threshold, device)
        results.append(metrics)
        
        print(f"{threshold:.2f}       {metrics['recall']*100:>6.2f}%    {metrics['precision']*100:>6.2f}%       {metrics['f1']:.4f}        {metrics['specificity']*100:>6.2f}%")
    
    # Find best thresholds for different goals
    print(f"\n{'='*60}")
    print(f"RECOMMENDATIONS:")
    print(f"{'='*60}\n")
    
    # Best F1 (balanced)
    best_f1_idx = np.argmax([r['f1'] for r in results])
    best_f1 = results[best_f1_idx]
    print(f"🎯 BEST F1-SCORE (Balanced):")
    print(f"   Threshold: {best_f1['threshold']:.2f}")
    print(f"   Recall: {best_f1['recall']*100:.2f}% | Precision: {best_f1['precision']*100:.2f}%")
    
    # Best for precision (> 85%)
    high_precision = [r for r in results if r['precision'] >= 0.85]
    if high_precision:
        best_prec = high_precision[np.argmax([r['recall'] for r in high_precision])]
        print(f"\n✅ BEST FOR PRECISION (>85%):")
        print(f"   Threshold: {best_prec['threshold']:.2f}")
        print(f"   Recall: {best_prec['recall']*100:.2f}% | Precision: {best_prec['precision']*100:.2f}%")
    
    # Best for recall (> 90%)
    high_recall = [r for r in results if r['recall'] >= 0.90]
    if high_recall:
        best_rec = high_recall[np.argmax([r['precision'] for r in high_recall])]
        print(f"\n✅ BEST FOR RECALL (>90%):")
        print(f"   Threshold: {best_rec['threshold']:.2f}")
        print(f"   Recall: {best_rec['recall']*100:.2f}% | Precision: {best_rec['precision']*100:.2f}%")
    
    # Save results
    output_file = Path('models') / 'threshold_optimization.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Results saved to {output_file}")


if __name__ == '__main__':
    main()
