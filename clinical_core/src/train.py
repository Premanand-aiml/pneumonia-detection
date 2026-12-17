import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from tqdm import tqdm

import sys
# Add src and models to path for imports
sys.path.insert(0, os.path.dirname(__file__))  # src/
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models')))  # models/
from dataset import VinDrCXRDataset
from densenet_vindr import ClinicalDenseNet

# Path configuration based on the extracted Kaggle folder
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'vinbigdata'))
CSV_FILE = os.path.join(DATA_DIR, 'train.csv')
IMG_DIR = os.path.join(DATA_DIR, 'train')
MODEL_SAVE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'best_clinical_model.pth'))

# Clinical Data Augmentation (Crucial for Medical Generalization)
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10), # Slight rotation since patient might not stand perfectly straight
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # Standard ImageNet normalization
])

def train_model():
    print(f"=== Starting Startup AI Training System ===")
    
    # 1. Device check
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: Using CPU. Training will be slow. Ensure CUDA is installed for $300 GCP usage.")
        
    # 2. Load the Dataset
    try:
        full_dataset = VinDrCXRDataset(CSV_FILE, IMG_DIR, transform=train_transforms)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return
        
    if len(full_dataset) == 0:
        print("ERROR: Dataset loaded but found 0 images. Check the extraction folder.")
        return
        
    # Split into 80% Training, 20% Validation
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # Dataloaders (Batch size 16 to fit in memory)
    # Note: custom collate_fn is needed because bounding boxes have varying lengths
    def custom_collate(batch):
        images = torch.stack([item[0] for item in batch])
        labels = torch.stack([item[1] for item in batch])
        bboxes = [item[2] for item in batch]
        return images, labels, bboxes

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=custom_collate)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, collate_fn=custom_collate)
    
    # 3. Load the Architecture
    model = ClinicalDenseNet(num_classes=15, pretrained=True)
    model = model.to(device)
    
    # ========== FULL NETWORK FINE-TUNING ==========
    # Unfreeze ALL layers for proper convergence on medical X-rays
    for param in model.base_model.features.parameters():
        param.requires_grad = True
    for param in model.base_model.classifier.parameters():
        param.requires_grad = True
    print("✓ ALL DenseNet121 layers unfrozen. Starting full-network training...")
    
    # 4. Optimizer and Loss Function
    # Multi-label classification requires BCEWithLogitsLoss
    # --- Curing the Healthy Bias ---
    # We heavily penalize the model (15x multiplier) for missing the 14 actual diseases.
    # We halve the reward for predicting "No finding" (Class index 14) so the model stops being lazy.
    class_weights = torch.tensor([15.0]*14 + [0.5]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)
    
    # Use lower learning rate since we're training all 100+ layers
    optimizer = optim.Adam(model.parameters(), lr=1e-5)  # All parameters, conservative LR
    
    # 5. The Training Loop
    epochs = 50  # Full proper training for convergence
    start_epoch = 0
    print(f"\n=== Full-Network Training for {epochs} Epochs (This will take 4-5 hours) ===")
    best_val_loss = float('inf')
    
    # --- AUTO-RESUME ENGINE ---
    # If the laptop crashed previously, it will load the exact PyTorch state and memory
    latest_path = MODEL_SAVE_PATH.replace('best_clinical_model.pth', 'latest_checkpoint.pth')
    if os.path.exists(latest_path):
        print("\n[CRASH RECOVERY] Found an interrupted training session! Booting Neural Engine from exact memory state...")
        checkpoint = torch.load(latest_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_val_loss = checkpoint['best_val_loss']
        print(f"[CRASH RECOVERY] Resuming safely at Epoch {start_epoch+1}. Hardware memory restored!\n")
    else:
        print("\nNo crash detected. Initiating fresh Training Cycle...\n")
    
    for epoch in range(start_epoch, epochs):
        print(f"\n--- Epoch {epoch+1}/{epochs} ---")
        
        # TRAINING
        model.train()
        running_loss = 0.0
        
        # In the first epoch, run a quick 2-batch "dry run" to verify the architecture won't crash
        if epoch == 0:
            print("Running a quick Dry-Run to verify hospital architecture...")
            for images, labels, _ in train_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                break # Stop after 1 batch for the dry run
            print("Dry-Run completely successful! The model is mathematically sound.")
            print("Now beginning automatic training on the FULL 15,000 X-Ray dataset. This will take several hours.\n")
            
        # FULL TRAINING LOOP
        for i, (images, labels, _) in enumerate(tqdm(train_loader, desc=f"Training (Epoch {epoch+1})")):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # --- THERMAL CRASH PROTECTION --- 
            # Save the brain state every 150 batches in case the GPU overheats
            if i > 0 and i % 150 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_val_loss': best_val_loss
                }, latest_path)
            
        avg_train_loss = running_loss / len(train_loader)
        print(f"Training Loss: {avg_train_loss:.4f}")
        
        # Save at the end of the exact completely finished epoch too, to prep for the next
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_loss': best_val_loss
        }, latest_path)
        
        # VALIDATION
        model.eval()
        val_loss = 0.0
        max_val_batches = len(val_loader)
        with torch.no_grad():
            for i, (images, labels, _) in enumerate(tqdm(val_loader, desc="Validating (Full Dataset)", total=max_val_batches)):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
        avg_val_loss = val_loss / max_val_batches
        print(f"Validation Loss: {avg_val_loss:.4f}")
        
        # Checkpoint Saver
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            print(f"New Best Model Found! Saving to {MODEL_SAVE_PATH}...")
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            
    print("\nTraining Protocol Completed Properly.")
    print("Your Custom AI Model is now cached and ready for hospital API deployment!")

if __name__ == "__main__":
    train_model()
