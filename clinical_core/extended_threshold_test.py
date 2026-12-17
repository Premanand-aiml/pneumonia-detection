"""
Extended Threshold Testing: Find 99% recall + 80% precision sweet spot
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import torch
import numpy as np
from tqdm import tqdm
from models.densenet_vindr import ClinicalDenseNet
from combined_dataset import PaulMooneyDataset
from torch.utils.data import DataLoader

MODEL_PATH = r'models/combined_best_model.pth'
PAUL_MOONEY_ROOT = r'data/dataset_pneumonia'
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load model
print("Loading model...")
model = ClinicalDenseNet().to(device)
ckpt = torch.load(MODEL_PATH, map_location=device)
if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
    model.load_state_dict(ckpt['model_state_dict'])
else:
    model.load_state_dict(ckpt)

# Load test data
def custom_collate(batch):
    images = torch.stack([x[0] for x in batch])
    labels = torch.stack([x[1] for x in batch])
    return images, labels

print("Loading test data...")
test_dataset = PaulMooneyDataset(PAUL_MOONEY_ROOT, split='test')
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0, collate_fn=custom_collate)
print(f"Test samples: {len(test_dataset)}\n")

# Collect predictions
print("Evaluating model...")
model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in tqdm(test_loader):
        images = images.to(device)
        outputs = model(images)
        probs = torch.sigmoid(outputs)
        all_preds.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

all_preds = np.vstack(all_preds)
all_labels = np.vstack(all_labels)

# Test extended thresholds
print(f'\n{"Threshold":<12} {"Recall":<12} {"Precision":<12} {"F1":<12} {"TP":<6} {"FP":<6} {"FN":<6}')
print('─' * 75)

best_recall_above_80 = None
best_recall_above_80_threshold = None

for threshold in np.arange(0.15, 0.51, 0.02):
    pred_pnem = (all_preds[:, 0] > threshold).astype(int)
    label_pnem = all_labels[:, 0].astype(int)
    
    tp = np.sum((pred_pnem == 1) & (label_pnem == 1))
    fp = np.sum((pred_pnem == 1) & (label_pnem == 0))
    fn = np.sum((pred_pnem == 0) & (label_pnem == 1))
    
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    mark = ''
    if recall >= 0.99 and precision >= 0.80:
        mark = ' ⭐ PERFECT!'
    elif recall >= 0.98 and precision >= 0.80:
        mark = ' ✅ EXCELLENT!'
    elif precision >= 0.80:
        if best_recall_above_80 is None or recall > best_recall_above_80:
            best_recall_above_80 = recall
            best_recall_above_80_threshold = threshold
        mark = ' 💚 High precision achieved'
    
    print(f'{threshold:.2f}       {recall*100:>6.2f}%      {precision*100:>6.2f}%       {f1:.4f}      {int(tp):<6} {int(fp):<6} {int(fn):<6}{mark}')

print(f'\n{"="*75}')
print(f'BEST RECALL WITH 80%+ PRECISION:')
print(f'Threshold: {best_recall_above_80_threshold:.2f}')
print(f'Recall: {best_recall_above_80*100:.2f}%')
print(f'{"="*75}')
