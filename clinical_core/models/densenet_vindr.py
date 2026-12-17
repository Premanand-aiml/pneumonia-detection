import torch
import torch.nn as nn
from torchvision import models

class ClinicalDenseNet(nn.Module):
    """
    Hospital-grade AI Architecture using Transfer Learning.
    We use DenseNet121 because it's widely considered the gold standard 
    for X-Ray image analysis (chexnet is based on it).
    """
    def __init__(self, num_classes=15, pretrained=True):
        super(ClinicalDenseNet, self).__init__()
        
        # Load the base Densenet model (pre-trained on 14 million images)
        # This saves immense compute time and easily fits your $300 budget threshold
        if pretrained:
            self.base_model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        else:
            self.base_model = models.densenet121(weights=None)
            
        # Freeze the early layers so we don't destroy the pre-trained shape/texture detectors
        for param in self.base_model.features.parameters():
            param.requires_grad = False
            
        # Unfreeze the very last DenseBlock for fine-tuning specifically on X-rays
        for param in self.base_model.features.denseblock4.parameters():
            param.requires_grad = True

        # Extract the number of input features to the final layer
        in_features = self.base_model.classifier.in_features
        
        # Replace the final classification head
        # We use a Linear layer outputting 28 probabilities (one for each VinDr disease label)
        self.base_model.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3), # Prevent overfitting on 18k images
            nn.Linear(512, num_classes)
        )
        
        # We will use BinaryCrossEntropyWithLogitsLoss during training, 
        # so we don't put a Sigmoid here explicitly
        
    def forward(self, x):
        """
        Takes in a standard batch of chest X-rays.
        Returns the raw logits for the 28 disease classes.
        """
        return self.base_model(x)

if __name__ == "__main__":
    # Test instantiation
    model = ClinicalDenseNet(pretrained=True)
    dummy_input = torch.randn(1, 3, 224, 224) # Batch of 1, 3 color channels, 224x224 pixels
    output = model(dummy_input)
    print(f"Model initialized. Output shape: {output.shape} (Expected: 1, 15)")
