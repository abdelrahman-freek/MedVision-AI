"""
Liver Lesion Classification Model
ResNet-based classifier for liver lesion classification from CT/MRI images
"""

import torch
import torch.nn as nn
import torchvision.models as models


class LiverLesionClassifier(nn.Module):
    """
    ResNet-based classifier for liver lesion classification
    Supports multiple lesion types: benign, malignant, etc.
    """
    def __init__(self, num_classes=3, in_channels=1):
        super(LiverLesionClassifier, self).__init__()
        
        # Load pretrained ResNet18
        self.backbone = models.resnet18(pretrained=True)
        
        # Modify first layer for single channel input
        if in_channels == 1:
            self.backbone.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
        
        # Replace final layer for classification
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        # Get features before final classification layer
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        
        # Classification
        output = self.backbone.fc(x)
        return output
    
    def get_features(self, x):
        """Extract features for Grad-CAM"""
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        
        return [x]

