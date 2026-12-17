"""
Test script to verify Grad-CAM heatmap generation works correctly
"""

import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.densenet_vindr import ClinicalDenseNet
from models.grad_cam import create_heatmap_image

def test_gradcam():
    """Test Grad-CAM heatmap generation"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model = ClinicalDenseNet(num_classes=15, pretrained=False)
    model_path = os.path.join(os.path.dirname(__file__), 'combined_best_model.pth')
    
    if os.path.exists(model_path):
        print("✅ Loading model...")
        checkpoint = torch.load(model_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        model.to(device)
        model.eval()
        print("✅ Model loaded successfully")
    else:
        print("❌ Model not found at:", model_path)
        return False
    
    # Create dummy image
    print("\n📝 Creating test image...")
    transformer = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dummy_image = torch.randn(1, 3, 224, 224).to(device)
    
    # Test Grad-CAM
    print("🧠 Generating Grad-CAM heatmap for pneumonia detection...")
    try:
        heatmap_data, confidence = create_heatmap_image(model, dummy_image, disease_class_idx=0, device=device)
        print(f"✅ Grad-CAM generated successfully!")
        print(f"   Heatmap shape: {heatmap_data.shape}")
        print(f"   Pneumonia confidence: {confidence * 100:.1f}%")
        print(f"   Data type: {heatmap_data.dtype}")
        print(f"   Value range: {heatmap_data.min()}-{heatmap_data.max()}")
        
        # Save test heatmap
        test_heatmap = Image.fromarray(heatmap_data)
        test_path = os.path.join(os.path.dirname(__file__), 'test_heatmap.png')
        test_heatmap.save(test_path)
        print(f"✅ Test heatmap saved to: {test_path}")
        
        return True
    except Exception as e:
        print(f"❌ Grad-CAM generation failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_gradcam()
    if success:
        print("\n✅ Grad-CAM test PASSED - ready for deployment!")
    else:
        print("\n❌ Grad-CAM test FAILED - check model and code")
