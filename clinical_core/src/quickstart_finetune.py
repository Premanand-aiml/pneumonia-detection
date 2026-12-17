"""
Quick-Start Script for Combined Dataset Fine-Tuning
Run this to start improving pneumonia detection now!
"""

import os
import sys
import torch
from pathlib import Path

def check_dependencies():
    """Verify all dependencies are installed"""
    print("\n✅ Checking dependencies...")
    
    required_packages = {
        'torch': torch,
        'torchvision': 'torchvision',
        'PIL': 'Pillow',
        'numpy': 'numpy',
        'tqdm': 'tqdm'
    }
    
    missing = []
    for name, module in required_packages.items():
        try:
            if isinstance(module, str):
                __import__(module)
            print(f"   ✓ {name}")
        except ImportError:
            missing.append(name)
            print(f"   ✗ {name} (missing)")
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print(f"   Install with: pip install {' '.join(missing)}")
        return False
    
    return True


def check_datasets():
    """Verify datasets exist"""
    print("\n✅ Checking datasets...")
    
    paths = {
        'VinBigData': r'C:\pneumonia-detection26\clinical_core\data\vinbigdata',
        'Paul Mooney': r'C:\pneumonia-detection26\clinical_core\data\dataset_pneumonia'
    }
    
    all_exist = True
    for name, path in paths.items():
        if Path(path).exists():
            print(f"   ✓ {name}: {path}")
        else:
            print(f"   ✗ {name}: NOT FOUND at {path}")
            all_exist = False
    
    return all_exist


def check_model():
    """Verify model exists"""
    print("\n✅ Checking model...")
    
    model_path = r'C:\pneumonia-detection26\clinical_core\models\best_clinical_model.pth'
    
    if Path(model_path).exists():
        print(f"   ✓ Best model found: {model_path}")
        
        # Check file size
        size_mb = Path(model_path).stat().st_size / (1024*1024)
        print(f"   ✓ Model size: {size_mb:.1f} MB")
        return True
    else:
        print(f"   ✗ Model NOT FOUND at {model_path}")
        return False


def check_gpu():
    """Check GPU availability"""
    print("\n✅ Checking GPU...")
    
    if torch.cuda.is_available():
        print(f"   ✓ GPU available: {torch.cuda.get_device_name(0)}")
        print(f"   ✓ CUDA version: {torch.version.cuda}")
        
        # Get GPU memory
        gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"   ✓ GPU memory: {gb:.1f} GB")
        return True
    else:
        print(f"   ⚠️  GPU NOT available - will use CPU (SLOW!)")
        print(f"   Training will take 10+ hours instead of 2-3 hours")
        return False


def main():
    """Main quick-start workflow"""
    print("\n" + "="*70)
    print("PNEUMONIA DETECTION: Combined Dataset Fine-Tuning Quick-Start")
    print("="*70)
    
    # Check all requirements
    deps_ok = check_dependencies()
    datasets_ok = check_datasets()
    model_ok = check_model()
    gpu_ok = check_gpu()
    
    print("\n" + "="*70)
    print("STATUS SUMMARY")
    print("="*70)
    
    status = {
        'Dependencies': '✅' if deps_ok else '❌',
        'Datasets': '✅' if datasets_ok else '❌',
        'Model': '✅' if model_ok else '❌',
        'GPU': '✅ (Fast)' if gpu_ok else '⚠️  (Slow)'
    }
    
    for item, status_str in status.items():
        print(f"{item:<20} {status_str}")
    
    if not (deps_ok and datasets_ok and model_ok):
        print("\n❌ SETUP INCOMPLETE")
        print("Fix the errors above before proceeding.")
        return False
    
    # All checks passed
    print("\n" + "="*70)
    print("✅ ALL CHECKS PASSED - READY TO FINE-TUNE!")
    print("="*70)
    
    # Estimated time
    if gpu_ok:
        print(f"\n⏱️  Estimated time: 2-3 hours (with GPU)")
    else:
        print(f"\n⏱️  Estimated time: 10-14 hours (CPU only - recommend GPU)")
    
    # Expected results
    print(f"\n📊 Expected results after fine-tuning:")
    print(f"   • Paul Mooney recall: 80%+ ✅")
    print(f"   • Paul Mooney precision: 95%+ ✅")
    print(f"   • VinBigData pneumonia recall: 65-75% (vs 44% now) ✅")
    print(f"   • Model saved: combined_best_model.pth ✅")
    
    # Ask for confirmation
    print("\n" + "="*70)
    response = input("\n🚀 Start fine-tuning now? (yes/no): ").strip().lower()
    
    if response in ['yes', 'y', '1', 'ok']:
        print("\n🔧 Starting fine-tuning...\n")
        
        # Change to correct directory
        os.chdir(r'C:\pneumonia-detection26\clinical_core')
        
        # Import and run training
        try:
            from src.train_combined_datasets import main as train_main
            train_main()
            print("\n✅ Training completed successfully!")
            return True
        except Exception as e:
            print(f"\n❌ Error during training: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
    else:
        print("\n⏸️  Fine-tuning cancelled. Run again when ready!")
        return False


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
