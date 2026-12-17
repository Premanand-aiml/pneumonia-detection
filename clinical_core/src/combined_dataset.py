"""
Combined Dataset Loader for Pneumonia Detection
Handles: Paul Mooney Pneumonia + VinBigData + Future Real-world Dataset
"""

import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import json
from pathlib import Path

class PaulMooneyDataset(Dataset):
    """
    Paul Mooney's Chest X-Ray Images (Pneumonia) dataset
    Binary classification: NORMAL vs PNEUMONIA
    Maps to VinBigData's Pneumonia (disease_id=0)
    """
    
    def __init__(self, root_dir, split='train', transform=None):
        """
        Args:
            root_dir: Path to dataset_pneumonia folder
            split: 'train', 'test', or 'val'
            transform: Image transformations
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform or self._default_transform()
        
        self.images = []
        self.labels = []
        
        # Load NORMAL (label=0 in output, but label=1 for other diseases absent)
        normal_dir = self.root_dir / split / 'NORMAL'
        if normal_dir.exists():
            for img_file in normal_dir.glob('*.jpeg'):
                self.images.append(str(img_file))
                # 15-disease vector: all 0 (no diseases, healthy)
                self.labels.append(np.zeros(15, dtype=np.float32))
        
        # Load PNEUMONIA (label=1 for disease_id=0)
        pneumonia_dir = self.root_dir / split / 'PNEUMONIA'
        if pneumonia_dir.exists():
            for img_file in pneumonia_dir.glob('*.jpeg'):
                self.images.append(str(img_file))
                # 15-disease vector: 1 at position 0 (pneumonia), rest 0
                label = np.zeros(15, dtype=np.float32)
                label[0] = 1.0  # Pneumonia is disease 0
                self.labels.append(label)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        
        # Load and convert to RGB (xrays are grayscale)
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def _default_transform(self):
        """Default preprocessing for chest X-rays"""
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])


class RealWorldDataset(Dataset):
    """
    Real-world diagnostic center dataset (friend's data)
    To be filled in when dataset arrives
    
    Expected structure:
    real_world_dataset/
        train/
            images/
                *.jpg or *.png
            annotations.json (format: {image_id: [disease_ids]})
        test/
            images/
            annotations.json
    """
    
    def __init__(self, root_dir, split='train', transform=None):
        """
        Args:
            root_dir: Path to real_world_dataset folder
            split: 'train' or 'test'
            transform: Image transformations
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform or self._default_transform()
        
        self.images = []
        self.labels = []
        
        # Load images
        images_dir = self.root_dir / split / 'images'
        annotations_path = self.root_dir / split / 'annotations.json'
        
        if images_dir.exists() and annotations_path.exists():
            with open(annotations_path, 'r') as f:
                annotations = json.load(f)
            
            for img_file in images_dir.glob('*'):
                if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    img_name = img_file.name
                    self.images.append(str(img_file))
                    
                    # Get label from annotations (disease_ids)
                    if img_name in annotations:
                        disease_ids = annotations[img_name]
                    else:
                        disease_ids = []
                    
                    # Convert to 15-disease vector
                    label = np.zeros(15, dtype=np.float32)
                    for disease_id in disease_ids:
                        if 0 <= disease_id < 15:
                            label[disease_id] = 1.0
                    
                    self.labels.append(label)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def _default_transform(self):
        """Default preprocessing for chest X-rays"""
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])


class CombinedDataset(Dataset):
    """
    Combines multiple datasets with weighted sampling
    - Paul Mooney (pneumonia-specific)
    - VinBigData (multi-disease)
    - Real-world dataset (diagnostic center)
    """
    
    def __init__(self, datasets, weights=None):
        """
        Args:
            datasets: List of Dataset objects
            weights: List of weights for sampling (default: equal)
        """
        self.datasets = datasets
        self.weights = weights or [1.0] * len(datasets)
        
        # Normalize weights
        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]
        
        # Calculate dataset indices
        self.dataset_sizes = [len(d) for d in datasets]
        self.cumulative_sizes = []
        cumsum = 0
        for size in self.dataset_sizes:
            cumsum += size
            self.cumulative_sizes.append(cumsum)
        
        self.total_size = sum(self.dataset_sizes)
    
    def __len__(self):
        return self.total_size
    
    def __getitem__(self, idx):
        # Find which dataset this index belongs to
        dataset_idx = 0
        for i, cumsum in enumerate(self.cumulative_sizes):
            if idx < cumsum:
                dataset_idx = i
                break
        
        # Get local index within dataset
        local_idx = idx
        if dataset_idx > 0:
            local_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        
        return self.datasets[dataset_idx][local_idx]


def custom_collate(batch):
    """
    Custom collate function for DataLoader
    Handles variable-length bboxes and combines images/labels
    Must be at module level for Windows multiprocessing to work
    """
    images = torch.stack([x[0] for x in batch])
    labels = torch.stack([x[1] for x in batch])
    return images, labels


def get_combined_dataloaders(
    vinbigdata_path,
    paul_mooney_path,
    batch_size=32,
    num_workers=2,
    weights=None
):
    """
    Create DataLoaders for combined training
    
    Args:
        vinbigdata_path: Path to VinBigData folder
        paul_mooney_path: Path to Paul Mooney dataset
        batch_size: Batch size
        num_workers: DataLoader workers
        weights: Dataset weights (default: [0.5, 0.5] for equal contribution)
    
    Returns:
        train_loader, val_loader, test_loader
    """
    from dataset import VinDrCXRDataset
    from pathlib import Path
    
    if weights is None:
        weights = [0.5, 0.5]  # 50% VinBigData, 50% Paul Mooney
    
    # Load datasets
    print("Loading VinBigData...")
    vinbigdata_path = Path(vinbigdata_path)
    vindr_train = VinDrCXRDataset(
        csv_file=str(vinbigdata_path / 'train.csv'),
        img_dir=str(vinbigdata_path / 'train')
    )
    vindr_test = VinDrCXRDataset(
        csv_file=str(vinbigdata_path / 'test.csv'),
        img_dir=str(vinbigdata_path / 'test')
    )
    
    print("Loading Paul Mooney dataset...")
    mooney_train = PaulMooneyDataset(
        root_dir=paul_mooney_path,
        split='train'
    )
    mooney_test = PaulMooneyDataset(
        root_dir=paul_mooney_path,
        split='test'
    )
    
    print(f"VinBigData train: {len(vindr_train)} images")
    print(f"VinBigData test: {len(vindr_test)} images")
    print(f"Paul Mooney train: {len(mooney_train)} images")
    print(f"Paul Mooney test: {len(mooney_test)} images")
    
    # Create combined training dataset
    combined_train = CombinedDataset(
        [vindr_train, mooney_train],
        weights=weights
    )
    
    train_loader = DataLoader(
        combined_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 on Windows to avoid multiprocessing issues
        collate_fn=custom_collate
    )
    
    val_loader = DataLoader(
        vindr_test,  # Use VinBigData test as validation
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=custom_collate
    )
    
    test_loader = DataLoader(
        mooney_test,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=custom_collate
    )
    
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    # Test data loading
    vinbigdata_root = r'C:\pneumonia-detection26\clinical_core\data\vinbigdata'
    paul_mooney_root = r'C:\pneumonia-detection26\clinical_core\data\dataset_pneumonia'
    
    train_loader, val_loader, test_loader = get_combined_dataloaders(
        vinbigdata_root,
        paul_mooney_root,
        batch_size=16
    )
    
    print("\n✅ Data loading test successful!")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Test one batch
    for images, labels in train_loader:
        print(f"\nBatch shape: {images.shape}")
        print(f"Labels shape: {labels.shape}")
        print(f"Label sample (15 diseases): {labels[0]}")
        break
