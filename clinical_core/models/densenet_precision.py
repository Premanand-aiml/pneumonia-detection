"""
ClinicalDenseNet with Enhanced Regularization for Precision
Reduces false positives through dropout and L2 regularization
"""
import torch
import torch.nn as nn
from torchvision import models


class ClinicalDenseNetPrecision(nn.Module):
    """
    Hospital-grade AI with enhanced regularization to reduce false positives.
    Higher dropout prevents overfitting which causes false pneumonia predictions.
    """
    def __init__(self, num_classes=15, pretrained=True, dropout_rate=0.5):
        super(ClinicalDenseNetPrecision, self).__init__()
        
        # Load base model
        if pretrained:
            self.base_model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        else:
            self.base_model = models.densenet121(weights=None)
        
        # Freeze early layers
        for param in self.base_model.features.parameters():
            param.requires_grad = False
        
        # Unfreeze last dense block
        for param in self.base_model.features.denseblock4.parameters():
            param.requires_grad = True
        
        in_features = self.base_model.classifier.in_features
        
        # Enhanced classifier with more regularization
        self.base_model.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),     # NEW: Batch normalization
            nn.ReLU(),
            nn.Dropout(dropout_rate), # HIGHER dropout (default 0.5 vs 0.3)
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.base_model(x)
    
    def get_l2_penalty(self):
        """Calculate L2 penalty for training loss"""
        l2_penalty = torch.tensor(0.).to(self.base_model.classifier[0].weight.device)
        for param in self.base_model.classifier.parameters():
            l2_penalty += torch.norm(param)
        return l2_penalty


# Alternate: Light regularization version
class ClinicalDenseNetBalanced(nn.Module):
    """
    Balanced version - moderate regularization for 85% precision target
    """
    def __init__(self, num_classes=15, pretrained=True):
        super(ClinicalDenseNetBalanced, self).__init__()
        
        if pretrained:
            self.base_model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        else:
            self.base_model = models.densenet121(weights=None)
        
        for param in self.base_model.features.parameters():
            param.requires_grad = False
        
        for param in self.base_model.features.denseblock4.parameters():
            param.requires_grad = True
        
        in_features = self.base_model.classifier.in_features
        
        self.base_model.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.4),  # Moderate dropout
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.base_model(x)
