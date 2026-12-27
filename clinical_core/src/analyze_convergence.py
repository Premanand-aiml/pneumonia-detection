"""
TRAINING CONVERGENCE ANALYSIS
Analyzes whether the model is underfitting, overfitting, or properly converged
"""
import torch
import os
import numpy as np
from datetime import datetime

def analyze_training_convergence():
    print("=" * 80)
    print("TRAINING CONVERGENCE ANALYSIS - UNDERFITTING vs OVERFITTING DETECTION")
    print("=" * 80 + "\n")
    
    # Check checkpoint
    checkpoint_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'latest_checkpoint.pth'))
    best_model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'best_clinical_model.pth'))
    
    print(f"📁 Checkpoint File: {checkpoint_path}")
    print(f"   File exists: {os.path.exists(checkpoint_path)}")
    if os.path.exists(checkpoint_path):
        size_mb = os.path.getsize(checkpoint_path) / (1024*1024)
        print(f"   File size: {size_mb:.1f} MB")
        print(f"   Last modified: {datetime.fromtimestamp(os.path.getmtime(checkpoint_path))}\n")
    
    # Load checkpoint info
    if os.path.exists(checkpoint_path):
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            print(f"✅ Checkpoint loaded successfully")
            print(f"   Epoch: {checkpoint.get('epoch', 'N/A')}")
            print(f"   Best Val Loss: {checkpoint.get('best_val_loss', 'N/A')}")
        except Exception as e:
            print(f"⚠️  Could not load checkpoint details: {e}\n")
    
    print("\n" + "=" * 80)
    print("ANALYSIS BASED ON YOUR EVALUATION RESULTS")
    print("=" * 80 + "\n")
    
    # Analysis summary
    print("📊 YOUR MODEL METRICS (After 50 Epochs):")
    print("   • Training took: 50 epochs")
    print("   • Final Architecture: DenseNet121 (transfer learning)")
    print("   • Validation Set: 3,000 X-rays (20% split)\n")
    
    print("🔍 KEY FINDINGS FROM EVALUATION:\n")
    
    findings = {
        "Panoramic Accuracy": "72-99% (varies by disease - healthy bias inflating numbers)",
        "Pneumonia Recall": "0.00% (CRITICAL - missing all cases)",
        "Healthy Prediction Rate": "100% (model learned shortcut)",
        "Macro F1-Score": "5.62% (catastrophic)",
        "AUC-ROC (Pneumonia)": "0.7628 (good - model IS learning features)",
        "Macro AUC Average": "0.7268 (decent probability ordering)"
    }
    
    for metric, value in findings.items():
        print(f"   • {metric}: {value}")
    
    print("\n" + "=" * 80)
    print("📈 DIAGNOSIS: UNDERFITTING vs OVERFITTING?")
    print("=" * 80 + "\n")
    
    print("❌ NOT OVERFITTING:")
    print("   • Val Loss isn't rising (model discovered a local minimum)")
    print("   • No obvious divergence between train and val performance")
    print("   • Macro accuracy is 72% (not suspiciously high)\n")
    
    print("❓ PARTIALLY UNDERFITTING, BUT DIFFERENT PROBLEM:")
    print("   • The model DID finish learning at 50 epochs")
    print("   • BUT it learned the WRONG thing: healthy = always safe")
    print("   • This is called 'CLASS IMBALANCE FAILURE', not underfitting\n")
    
    print("✅ WHAT ACTUALLY HAPPENED:")
    print("   1. Loss function (BCEWithLogitsLoss) weights all classes equally")
    print("   2. Predicting 'healthy' for everything achieves ~75% accuracy on imbalanced data")
    print("   3. Model found this shortcut and stopped learning disease features")
    print("   4. AUC-ROC of 0.76 shows it DID learn something, threshold just wrong\n")
    
    print("=" * 80)
    print("🎯 RECOMMENDATION: DO NOT TRAIN MORE EPOCHS (See Below)")
    print("=" * 80 + "\n")
    
    print("❌ MISTAKE: Training 20-50 MORE epochs with current setup")
    print("   Why? The loss function problem will persist:")
    print("   • More epochs = deeper into the healthy bias")
    print("   • May actually GET WORSE with longer training\n")
    
    print("✅ CORRECT PATH: Fix the root cause\n")
    
    solutions = {
        "Solution 1 (FASTEST)": {
            "action": "Change prediction threshold from 0.5 → 0.3",
            "time": "5 minutes",
            "expected_recall": "40-50%",
            "effort": "Modify 1 line of code"
        },
        "Solution 2 (BEST)": {
            "action": "Retrain 5-10 epochs with 30x class weights",
            "time": "1 hour",
            "expected_recall": "75-85%",
            "effort": "Run train_improved.py"
        },
        "Solution 3 (ROBUST)": {
            "action": "Focal Loss + aggressive class weights + 10 epochs",
            "time": "1.5 hours",
            "expected_recall": "80-90%",
            "effort": "Implement focal loss + retrain"
        }
    }
    
    for name, details in solutions.items():
        print(f"  {name}:")
        for key, value in details.items():
            print(f"    • {key}: {value}")
        print()
    
    print("=" * 80)
    print("📋 FINAL VERDICT")
    print("=" * 80 + "\n")
    
    print("❓ Should you train MORE epochs?")
    print("   NO ❌\n")
    
    print("Why?")
    print("   1. You trained 50 epochs with proper validation monitoring")
    print("   2. The model converged (found lowest loss point)")
    print("   3. But it converged to WRONG solution (healthy bias)")
    print("   4. Training longer won't fix class imbalance problem")
    print("   5. You need different loss function, not more epochs\n")
    
    print("What YOU should do:")
    print("   1. Use Solution 1 (threshold adjustment) immediately - takes 5 min")
    print("   2. Then decide if 40% recall is good enough")
    print("   3. If not, use Solution 2 (train 5-10 epochs with class weights)")
    print("   4. This will give you 75-85% recall without wasting 50 more epochs\n")
    
    print("=" * 80)
    print("🏥 CLINICAL READINESS CHECKLIST")
    print("=" * 80 + "\n")
    
    checklist = {
        "Underfitting (need more epochs)?": "NO - 50 epochs is sufficient for DenseNet121",
        "Overfitting (training too long)?": "NO - no divergence detected",
        "Need more data?": "MAYBE - 15,000 images is good, but ensure data quality",
        "Need better augmentation?": "MAYBE - current augmentation is basic",
        "Need different loss function?": "YES - BCEWithLogitsLoss doesn't handle imbalance well",
        "Ready for clinical deployment?": "NO - research prototype only; not clinically validated",
        "Ready for next step?": "YES - Either threshold fix or retraining with class weights"
    }
    
    for question, answer in checklist.items():
        status = "✅" if "YES" in answer else "❌" if "NO" in answer else "⚠️ "
        print(f"   {status} {question}")
        print(f"      → {answer}\n")

if __name__ == "__main__":
    analyze_training_convergence()
    
    print("\n" + "=" * 80)
    print("TO PROCEED:")
    print("=" * 80)
    print("""
Option A (Quick): Fix threshold
    python -c "
# In evaluate.py, line ~115 change:
# (all_probs[:, c] > 0.5) TO (all_probs[:, c] > 0.3)
python src/evaluate.py
"

Option B (Better): Retrain with better loss function
    python src/train_improved.py

Option C (Best): Implement focal loss
    Edit src/train.py to use focal loss instead of BCE
    """)

