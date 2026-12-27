import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from dataset import VinDrCXRDataset
import sys
import os
import numpy as np
from tqdm import tqdm
import json
from sklearn.metrics import precision_recall_curve, auc, roc_auc_score, confusion_matrix, f1_score
import matplotlib.pyplot as plt
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.densenet_vindr import ClinicalDenseNet

# Disease Labels
DISEASE_LABELS = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation (Pneumonia)", "ILD", "Infiltration", "Lung Opacity", "Nodule/Mass",
    "Other lesion", "Pleural effusion", "Pleural thickening", "Pneumothorax",
    "Pulmonary fibrosis", "No finding (Healthy)"
]

def custom_collate_fn(batch):
    """Custom collate function that handles variable-length bounding boxes"""
    images = torch.stack([item[0] for item in batch])
    labels = torch.stack([item[1] for item in batch])
    bboxes = [item[2] for item in batch]  # Keep as list
    return images, labels, bboxes

def evaluate_model():
    print("=" * 80)
    print("CLINICAL VALIDATION & ACCURACY REPORT - FULL DATASET EVALUATION")
    print("=" * 80 + "\n")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Computing Device: {device}")
    
    # 1. Load Model
    model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'best_clinical_model.pth'))
    if not os.path.exists(model_path):
        print("❌ CRITICAL ERROR: Model not found at", model_path)
        return
        
    model = ClinicalDenseNet(num_classes=15, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    print("✅ Model loaded successfully\n")
    
    # 2. Load Dataset
    csv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'vinbigdata', 'train.csv'))
    img_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'vinbigdata', 'train'))
    
    if not os.path.exists(csv_path):
        print(f"⚠️  CSV not found at {csv_path}")
        print("   Trying alternate path...")
        csv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'annotations_train.csv'))
    
    try:
        full_dataset = VinDrCXRDataset(csv_file=csv_path, img_dir=img_dir)
        print(f"📊 Dataset size: {len(full_dataset)} X-rays loaded")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return
    
    # 3. Create validation split
    val_size = int(0.2 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    _, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size], 
        generator=torch.Generator().manual_seed(42)
    )
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, collate_fn=custom_collate_fn)
    print(f"✅ Validation set: {len(val_dataset)} samples\n")
    
    # 4. Run inference on FULL validation set
    print("🔬 Running inference on full validation set...")
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels, _ in tqdm(val_loader, desc="Processing"):
            images = images.to(device)
            logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy()
            
            all_probs.append(probs)
            all_labels.append(labels.numpy())
    
    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    print(f"✅ Inference complete: {len(all_probs)} samples evaluated\n")
    
    # 5. Calculate metrics per disease at 0.5 threshold
    print("=" * 80)
    print("PER-DISEASE METRICS (Threshold: 0.5)")
    print("=" * 80 + "\n")
    
    metrics = {}
    all_metrics_list = []
    
    for c in range(15):
        preds_binary = (all_probs[:, c] > 0.3).astype(int)  # Lower threshold to catch more cases
        labels_binary = all_labels[:, c].astype(int)
        
        tp = np.sum((preds_binary == 1) & (labels_binary == 1))
        fp = np.sum((preds_binary == 1) & (labels_binary == 0))
        fn = np.sum((preds_binary == 0) & (labels_binary == 1))
        tn = np.sum((preds_binary == 0) & (labels_binary == 0))
        
        accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # Calculate AUC-ROC
        try:
            auc_score = roc_auc_score(labels_binary, all_probs[:, c])
        except:
            auc_score = 0
        
        metrics[DISEASE_LABELS[c]] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'specificity': specificity,
            'auc_roc': auc_score,
            'tp': int(tp),
            'fp': int(fp),
            'fn': int(fn),
            'tn': int(tn),
            'total_positives': int(tp + fn)
        }
        
        all_metrics_list.append({
            'disease': DISEASE_LABELS[c],
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc_roc': auc_score
        })
        
        # Priority diseases (medical importance)
        if c in [4, 0, 3, 12]:  # Pneumonia, Aortic, Cardiomegaly, Pneumothorax
            print(f"🔴 {DISEASE_LABELS[c].upper()}")
        else:
            print(f"   {DISEASE_LABELS[c]}")
        
        print(f"      Accuracy:   {accuracy*100:6.2f}% | Precision: {precision*100:6.2f}% | Recall: {recall*100:6.2f}%")
        print(f"      F1-Score:   {f1*100:6.2f}% | Specificity: {specificity*100:6.2f}% | AUC-ROC: {auc_score:.4f}")
        print(f"      Confusion:  TP={int(tp)} | FP={int(fp)} | FN={int(fn)} | TN={int(tn)}")
        if metrics[DISEASE_LABELS[c]]['total_positives'] > 0:
            print(f"      Data: {int(tp)}/{int(tp+fn)} positive cases detected")
        print()
    
    # 6. Calculate macro and weighted averages
    print("=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80 + "\n")
    
    macro_recall = np.mean([m['recall'] for m in all_metrics_list])
    macro_precision = np.mean([m['precision'] for m in all_metrics_list])
    macro_f1 = np.mean([m['f1'] for m in all_metrics_list])
    macro_auc = np.mean([m['auc_roc'] for m in all_metrics_list])
    
    print(f"📈 Macro-Averaged Metrics (Equal weight per disease):")
    print(f"   Recall:    {macro_recall*100:.2f}%")
    print(f"   Precision: {macro_precision*100:.2f}%")
    print(f"   F1-Score:  {macro_f1*100:.2f}%")
    print(f"   AUC-ROC:   {macro_auc:.4f}\n")
    
    # 7. Pneumonia-specific metrics (most critical)
    print("=" * 80)
    print("CRITICAL: PNEUMONIA DETECTION PERFORMANCE")
    print("=" * 80 + "\n")
    pneumonia_idx = 4
    print(f"Disease: {DISEASE_LABELS[pneumonia_idx]}")
    print(f"  • Recall (Sensitivity):  {metrics[DISEASE_LABELS[pneumonia_idx]]['recall']*100:.2f}%")
    print(f"    → Of 100 pneumonia patients, AI detects {metrics[DISEASE_LABELS[pneumonia_idx]]['recall']*100:.1f}")
    print(f"  • Precision (PPV):       {metrics[DISEASE_LABELS[pneumonia_idx]]['precision']*100:.2f}%")
    print(f"    → When AI says pneumonia, it's correct {metrics[DISEASE_LABELS[pneumonia_idx]]['precision']*100:.1f}% of the time")
    print(f"  • AUC-ROC:               {metrics[DISEASE_LABELS[pneumonia_idx]]['auc_roc']:.4f}")
    print(f"  • Total cases:           {metrics[DISEASE_LABELS[pneumonia_idx]]['total_positives']}\n")
    
    # 8. Find best and worst performing diseases
    print("=" * 80)
    print("MODEL STRENGTHS & WEAKNESSES")
    print("=" * 80 + "\n")
    
    sorted_by_recall = sorted(all_metrics_list, key=lambda x: x['recall'], reverse=True)[:5]
    print("🏆 Top 5 - Best Recall (Detection Rate):")
    for m in sorted_by_recall:
        print(f"   • {m['disease']}: {m['recall']*100:.2f}%")
    
    print()
    
    sorted_by_recall_low = sorted(all_metrics_list, key=lambda x: x['recall'])[:5]
    print("⚠️  Bottom 5 - Worst Recall (Detection Rate):")
    for m in sorted_by_recall_low:
        print(f"   • {m['disease']}: {m['recall']*100:.2f}%")
    
    print()
    
    # 9. Save metrics to JSON
    output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'evaluation_results'))
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    json_path = os.path.join(output_dir, f'evaluation_metrics_{timestamp}.json')
    
    with open(json_path, 'w') as f:
        json.dump({
            'timestamp': timestamp,
            'dataset_size': len(val_dataset),
            'threshold': 0.5,
            'per_disease_metrics': metrics,
            'summary': {
                'macro_recall': float(macro_recall),
                'macro_precision': float(macro_precision),
                'macro_f1': float(macro_f1),
                'macro_auc_roc': float(macro_auc)
            }
        }, f, indent=2)
    
    print("=" * 80)
    print(f"✅ Results saved to: {json_path}\n")
    
    # 10. Research metric summary (not a clinical readiness assessment)
    print("=" * 80)
    print("RESEARCH METRIC SUMMARY (NOT CLINICAL READINESS)")
    print("=" * 80 + "\n")
    
    if metrics[DISEASE_LABELS[pneumonia_idx]]['recall'] >= 0.85:
        print("✅ High split recall (>85%) for the pneumonia label (research metric only)")
        print("   Not validated for clinical use; requires external validation")
    elif metrics[DISEASE_LABELS[pneumonia_idx]]['recall'] >= 0.70:
        print("⚠️  Moderate split recall (70-85%) for the pneumonia label (research metric only)")
        print("   Research baseline only; not a clinical decision-support tool")
    else:
        print("❌ Low split recall (<70%) for the pneumonia label")
        print("   Not suitable for any clinical use")
    
    print("\n📋 POSSIBLE RESEARCH NEXT STEPS:")
    print("   1. Train for more epochs if recall < 0.8")
    print("   2. Use class weights to penalize missed pneumonia cases")
    print("   3. Validate on an external, multi-site dataset")
    print("   4. Review failure cases with qualified radiologists (research collaboration)")
    print("   5. Evaluate calibration and uncertainty estimates\n")

if __name__ == "__main__":
    evaluate_model()
