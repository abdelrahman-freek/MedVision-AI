"""
Lung Nodule Detection Model
3D CNN for detecting and localizing lung nodules in CT scans
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv3DBlock(nn.Module):
    """3D Convolution block with batch normalization"""
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super(Conv3DBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size, padding=padding),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)


class LungNoduleDetection(nn.Module):
    """
    3D CNN for lung nodule detection
    Returns bounding box predictions and classification scores
    """
    def __init__(self, in_channels=1, num_classes=2):
        super(LungNoduleDetection, self).__init__()
        
        # Feature extraction layers
        self.conv1 = Conv3DBlock(in_channels, 32)
        self.pool1 = nn.MaxPool3d(2, 2)
        
        self.conv2 = Conv3DBlock(32, 64)
        self.pool2 = nn.MaxPool3d(2, 2)
        
        self.conv3 = Conv3DBlock(64, 128)
        self.pool3 = nn.MaxPool3d(2, 2)
        
        self.conv4 = Conv3DBlock(128, 256)
        self.pool4 = nn.MaxPool3d(2, 2)
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        
        # Classification head
        self.fc1 = nn.Linear(256, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)
        
        # Detection head (for bounding box regression)
        self.bbox_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 6)  # x, y, z, width, height, depth
        )
        
    def forward(self, x):
        # Feature extraction
        x = self.conv1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.pool2(x)
        
        x = self.conv3(x)
        x = self.pool3(x)
        
        x = self.conv4(x)
        features = x  # Save for Grad-CAM
        x = self.pool4(x)
        
        # Global pooling
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        
        # Classification
        cls_out = self.fc1(x)
        cls_out = self.dropout(cls_out)
        cls_out = self.fc2(cls_out)
        
        # Bounding box regression
        bbox_out = self.bbox_head(x)
        
        return cls_out, bbox_out
    
    def get_features(self, x):
        """Extract features for Grad-CAM"""
        x = self.conv1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.pool2(x)
        
        x = self.conv3(x)
        x = self.pool3(x)
        
        x = self.conv4(x)
        
        return [x]

