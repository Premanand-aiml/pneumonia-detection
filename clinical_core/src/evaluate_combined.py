"""
Evaluation Script: Combined Dataset Results
Compares pneumonia detection performance on both datasets
Shows: Recall, Precision, F1-score for pneumonia and other diseases
"""

import torch
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
from datetime import datetime

from models.densenet_vindr import ClinicalDenseNet
from combined_dataset import PaulMooneyDataset, VinDrCXRDataset
from torch.utils.data import DataLoader


def evaluate_pneumonia_detection(model, test_loader, dataset_name='Test', threshold=0.5, device='cuda'):
    """
    Comprehensive evaluation for pneumonia detection
    Returns per-disease metrics with focus on pneumonia
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    print(f"\n{'='*60}")
    print(f"Evaluating on {dataset_name} Set")
    print(f"{'='*60}\n")
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=f'{dataset_name} Eval'):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            probs = torch.sigmoid(outputs)
            
            all_preds.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    
    # Disease names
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
    
    # Calculate metrics
    predictions = (all_preds > threshold).astype(int)
    
    results = {
        'dataset': dataset_name,
        'timestamp': datetime.now().isoformat(),
        'threshold': threshold,
        'total_samples': len(all_labels),
        'diseases': {}
    }
    
    print(f"\n{'Disease Name':<30} {'Recall':<10} {'Precision':<10} {'F1':<10} {'Detected':<10}")
    print(f"{'-'*70}")
    
    pneumonia_metrics = None
    
    for i in range(15):
        pred_i = predictions[:, i]
        label_i = all_labels[:, i].astype(int)
        
        tp = np.sum((pred_i == 1) & (label_i == 1))
        fp = np.sum((pred_i == 1) & (label_i == 0))
        fn = np.sum((pred_i == 0) & (label_i == 1))
        tn = np.sum((pred_i == 0) & (label_i == 0))
        
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        detected = tp + fn  # Total positive cases in dataset
        
        results['diseases'][disease_names[i]] = {
            'recall': float(recall),
            'precision': float(precision),
            'f1_score': float(f1),
            'specificity': float(specificity),
            'true_positives': int(tp),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_negatives': int(tn),
            'detected_in_dataset': int(detected)
        }
        
        # Highlight pneumonia
        marker = '🔴 PNEUMONIA' if i == 0 else '   '
        print(f"{marker} {disease_names[i]:<30} {recall*100:>6.2f}%  {precision*100:>6.2f}%  {f1:>6.4f}  {detected:>6}")
        
        if i == 0:
            pneumonia_metrics = {
                'recall': recall,
                'precision': precision,
                'f1': f1,
                'specificity': specificity,
                'tp': tp,
                'fp': fp,
                'fn': fn
            }
    
    # Summary statistics
    print(f"\n{'='*70}")
    
    if pneumonia_metrics:
        print(f"\n🎯 PNEUMONIA DETECTION SUMMARY ({dataset_name}):")
        print(f"   ✓ Recall:     {pneumonia_metrics['recall']*100:.2f}% (caught {pneumonia_metrics['tp']}/{pneumonia_metrics['tp'] + pneumonia_metrics['fn']} cases)")
        print(f"   ✓ Precision:  {pneumonia_metrics['precision']*100:.2f}% ({pneumonia_metrics['tp']} correct detections, {pneumonia_metrics['fp']} false alarms)")
        print(f"   ✓ F1-Score:   {pneumonia_metrics['f1']:.4f}")
        print(f"   ✓ Specificity: {pneumonia_metrics['specificity']*100:.2f}% (correctly ruled out healthy cases)")
        
        # Clinical assessment
        print(f"\n📋 Clinical Readiness:")
        if pneumonia_metrics['recall'] >= 0.80 and pneumonia_metrics['precision'] >= 0.95:
            print(f"   ✅ CLINICALLY VIABLE: Meets 80% recall and 95% precision targets")
        elif pneumonia_metrics['recall'] >= 0.75:
            print(f"   ⚠️  CLOSE TO CLINICAL: {pneumonia_metrics['recall']*100:.1f}% recall (target: 80%+)")
        else:
            print(f"   ❌ NOT CLINICAL: {pneumonia_metrics['recall']*100:.1f}% recall (target: 80%+)")
    
    print(f"\n{'='*70}\n")
    
    return results


def compare_models(current_model_path, combined_model_path, data_path):
    """
    Compare original 50-epoch model vs combined-dataset fine-tuned model
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    vinbigdata_path = Path(data_path) / 'vinbigdata'
    paul_mooney_path = Path(data_path) / 'dataset_pneumonia'
    
    # Load datasets
    print("Loading test datasets...")
    
    def custom_collate(batch):
        images = torch.stack([x[0] for x in batch])
        labels = torch.stack([x[1] for x in batch])
        return images, labels
    
    # Paul Mooney test
    print(f"Paul Mooney: {len(list((paul_mooney_path / 'test' / 'NORMAL').glob('*.jpeg'))) + len(list((paul_mooney_path / 'test' / 'PNEUMONIA').glob('*.jpeg')))} test images")
    mooney_test = PaulMooneyDataset(paul_mooney_path, split='test')
    mooney_loader = DataLoader(mooney_test, batch_size=32, shuffle=False, num_workers=2, collate_fn=custom_collate)
    
    # VinBigData test
    print(f"VinBigData: ~3000 test images")
    vindr_test = VinDrCXRDataset(vinbigdata_path, split='val')
    vindr_loader = DataLoader(vindr_test, batch_size=32, shuffle=False, num_workers=2, collate_fn=custom_collate)
    
    # Load models
    print("\nLoading models...")
    model = ClinicalDenseNet().to(device)
    
    print(f"\n{'='*70}")
    print(f"MODEL COMPARISON: Original vs Combined-Dataset Fine-Tuned")
    print(f"{'='*70}\n")
    
    # Evaluate original model
    print("1️⃣  ORIGINAL MODEL (50-epoch, VinBigData only)")
    checkpoint = torch.load(current_model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    results_mooney_orig = evaluate_pneumonia_detection(model, mooney_loader, 'Paul Mooney Test', device=device)
    results_vindr_orig = evaluate_pneumonia_detection(model, vindr_loader, 'VinBigData Test', device=device)
    
    # Evaluate fine-tuned model
    print("\n2️⃣  FINE-TUNED MODEL (Combined Datasets)")
    checkpoint = torch.load(combined_model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    results_mooney_new = evaluate_pneumonia_detection(model, mooney_loader, 'Paul Mooney Test', device=device)
    results_vindr_new = evaluate_pneumonia_detection(model, vindr_loader, 'VinBigData Test', device=device)
    
    # Comparison summary
    print(f"\n{'='*70}")
    print(f"IMPROVEMENT SUMMARY")
    print(f"{'='*70}\n")
    
    pneumonia_mooney_orig = results_mooney_orig['diseases']['Pneumonia/Infiltrate']
    pneumonia_mooney_new = results_mooney_new['diseases']['Pneumonia/Infiltrate']
    
    recall_improvement = (pneumonia_mooney_new['recall'] - pneumonia_mooney_orig['recall']) * 100
    precision_improvement = (pneumonia_mooney_new['precision'] - pneumonia_mooney_orig['precision']) * 100
    
    print(f"Paul Mooney Dataset (Pneumonia Specific):")
    print(f"  Recall:    {pneumonia_mooney_orig['recall']*100:>6.2f}% → {pneumonia_mooney_new['recall']*100:>6.2f}% ({recall_improvement:+.2f}%)")
    print(f"  Precision: {pneumonia_mooney_orig['precision']*100:>6.2f}% → {pneumonia_mooney_new['precision']*100:>6.2f}% ({precision_improvement:+.2f}%)")
    
    pneumonia_vindr_orig = results_vindr_orig['diseases']['Pneumonia/Infiltrate']
    pneumonia_vindr_new = results_vindr_new['diseases']['Pneumonia/Infiltrate']
    
    print(f"\nVinBigData Dataset (Multi-disease):")
    print(f"  Recall:    {pneumonia_vindr_orig['recall']*100:>6.2f}% → {pneumonia_vindr_new['recall']*100:>6.2f}%")
    print(f"  Precision: {pneumonia_vindr_orig['precision']*100:>6.2f}% → {pneumonia_vindr_new['precision']*100:>6.2f}%")
    
    # Save comparison results
    comparison = {
        'timestamp': datetime.now().isoformat(),
        'paul_mooney': {
            'original': pneumonia_mooney_orig,
            'fine_tuned': pneumonia_mooney_new,
            'improvement': {
                'recall_pct': recall_improvement,
                'precision_pct': precision_improvement
            }
        },
        'vinbigdata': {
            'original': pneumonia_vindr_orig,
            'fine_tuned': pneumonia_vindr_new
        }
    }
    
    output_file = Path('models') / f'model_comparison_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    with open(output_file, 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print(f"\n✅ Comparison saved to {output_file}")


if __name__ == '__main__':
    import sys
    
    VINBIGDATA_ROOT = r'C:\pneumonia-detection26\clinical_core\data\vinbigdata'
    PAUL_MOONEY_ROOT = r'C:\pneumonia-detection26\clinical_core\data\dataset_pneumonia'
    DATA_ROOT = r'C:\pneumonia-detection26\clinical_core\data'
    CURRENT_MODEL = r'C:\pneumonia-detection26\clinical_core\models\best_clinical_model.pth'
    COMBINED_MODEL = r'C:\pneumonia-detection26\clinical_core\models\combined_best_model.pth'
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")
    
    # Option 1: Evaluate single model
    if len(sys.argv) > 1 and sys.argv[1] == 'single':
        model = ClinicalDenseNet().to(device)
        checkpoint = torch.load(CURRENT_MODEL, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        def custom_collate(batch):
            images = torch.stack([x[0] for x in batch])
            labels = torch.stack([x[1] for x in batch])
            return images, labels
        
        mooney_test = PaulMooneyDataset(PAUL_MOONEY_ROOT, split='test')
        mooney_loader = DataLoader(mooney_test, batch_size=32, shuffle=False, collate_fn=custom_collate)
        
        evaluate_pneumonia_detection(model, mooney_loader, 'Paul Mooney Test', device=device)
    
    # Option 2: Compare models
    else:
        compare_models(CURRENT_MODEL, COMBINED_MODEL, DATA_ROOT)
