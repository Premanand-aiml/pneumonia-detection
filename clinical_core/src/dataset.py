import os
import pydicom
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class VinDrCXRDataset(Dataset):
    """
    PyTorch Dataset loader for VinDr-CXR annotations.
    Parses DICOM images and matches them with manual radiologist annotations.
    """
    def __init__(self, csv_file, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        
        # Load the CSV, but only if the file exists (to prevent crash before user downloads data)
        if os.path.exists(csv_file):
            self.df = pd.read_csv(csv_file)
            
            # Group by image_id because one image can have multiple disease annotations
            self.image_ids = self.df['image_id'].unique()
            print(f"Loaded {len(self.image_ids)} unique X-ray images from annotations.")
        else:
            self.df = None
            self.image_ids = []
            print(f"Warning: {csv_file} not found. Please follow the instructions in data/README.md to download the dataset.")

        # Kaggle VinBigData has 15 classes (0-13 for lesions, 14 for 'No finding')
        self.num_classes = 15

    def __len__(self):
        return len(self.image_ids)

    def read_dicom(self, path):
        """Reads a DICOM clinical medical image and converts to a normalized Numpy array."""
        dicom = pydicom.dcmread(path)
        data = dicom.pixel_array
        
        # Some X-rays are inverted (PhotometricInterpretation == MONOCHROME1)
        if "PhotometricInterpretation" in dicom and dicom.PhotometricInterpretation == "MONOCHROME1":
            data = np.amax(data) - data
            
        data = data - np.min(data)
        if np.max(data) != 0:
            data = data / np.max(data)
            
        data = (data * 255).astype(np.uint8)
        return data

    def __getitem__(self, idx):
        if self.df is None:
            raise FileNotFoundError("Dataset CSV annotations missing. Please download the data.")
            
        img_id = self.image_ids[idx]
        
        # Determine if we are using original DICOMs or the resized PNGs
        dicom_path = os.path.join(self.img_dir, f"{img_id}.dicom")
        png_path = os.path.join(self.img_dir, f"{img_id}.png")
        jpg_path = os.path.join(self.img_dir, f"{img_id}.jpg")
        
        if os.path.exists(png_path):
            image = Image.open(png_path).convert('RGB')
        elif os.path.exists(jpg_path):
            image = Image.open(jpg_path).convert('RGB')
        elif os.path.exists(dicom_path):
            image_array = self.read_dicom(dicom_path)
            image = Image.fromarray(image_array).convert('RGB')
        else:
            raise FileNotFoundError(f"Image not found for ID {img_id}")

        
        # Get all annotations for this specific image
        img_annotations = self.df[self.df['image_id'] == img_id]
        
        # Build the Multi-Label Target Vector (1 for present, 0 for absent)
        labels = np.zeros(self.num_classes, dtype=np.float32)
        bounding_boxes = []
        
        for _, row in img_annotations.iterrows():
            class_id = int(row['class_id'])
            labels[class_id] = 1.0 # 100% positive probability
            
            # If the disease has a clear location, save the coordinates
            if pd.notna(row['x_min']):
                bounding_boxes.append([
                    row['class_id'], 
                    row['x_min'], row['y_min'], 
                    row['x_max'], row['y_max']
                ])
        
        # Apply standard augmentations/normalizations if provided
        if self.transform:
            image = self.transform(image)
        else:
            # Default transformation to get it into a PyTorch tensor
            default_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
            ])
            image = default_transform(image)
            
        return image, torch.tensor(labels), bounding_boxes

# Simple test stub to verify structure
if __name__ == "__main__":
    print("Clinical Dataloader initialized successfully.")
    print("Waiting for data download to perform tests...")
