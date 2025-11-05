"""
Grad-CAM (Gradient-weighted Class Activation Mapping) Implementation
For visualizing model attention and explainability
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.hook_layers()
    
    def hook_layers(self):
        """Register forward and backward hooks"""
        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]
        
        def forward_hook(module, input, output):
            self.activations = output
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
    
    def generate_cam(self, input_image, class_idx=None):
        """
        Generate Grad-CAM heatmap
        
        Args:
            input_image: Input tensor (B, C, H, W)
            class_idx: Class index for which to generate CAM. If None, uses max prediction
        
        Returns:
            Heatmap as numpy array
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_image)
        
        # If class_idx not specified, use the predicted class
        if class_idx is None:
            class_idx = output.argmax(dim=1)
        
        # Backward pass
        self.model.zero_grad()
        loss = output[:, class_idx].sum()
        loss.backward()
        
        # Calculate weights
        gradients = self.gradients[0].cpu().data.numpy()
        activations = self.activations[0].cpu().data.numpy()
        
        # Global average pooling of gradients
        weights = np.mean(gradients, axis=(2, 3), keepdims=True)
        
        # Generate CAM
        cam = np.sum(weights * activations, axis=1)
        cam = np.maximum(cam, 0)  # ReLU
        
        # Normalize
        cam = cam - np.min(cam)
        cam = cam / (np.max(cam) + 1e-8)
        
        return cam[0]  # Return single channel
    
    def generate_cam_3d(self, input_image, class_idx=None):
        """
        Generate Grad-CAM for 3D images (for lung nodule detection)
        
        Args:
            input_image: Input tensor (B, C, D, H, W)
            class_idx: Class index for which to generate CAM
        
        Returns:
            Heatmap as numpy array (D, H, W)
        """
        self.model.eval()
        
        # Forward pass
        output, _ = self.model(input_image)
        
        if class_idx is None:
            class_idx = output.argmax(dim=1)
        
        # Backward pass
        self.model.zero_grad()
        loss = output[:, class_idx].sum()
        loss.backward()
        
        # Calculate weights
        gradients = self.gradients[0].cpu().data.numpy()
        activations = self.activations[0].cpu().data.numpy()
        
        # Global average pooling of gradients
        weights = np.mean(gradients, axis=(2, 3, 4), keepdims=True)
        
        # Generate CAM
        cam = np.sum(weights * activations, axis=1)
        cam = np.maximum(cam, 0)  # ReLU
        
        # Normalize
        cam = cam - np.min(cam)
        cam = cam / (np.max(cam) + 1e-8)
        
        # Take middle slice for visualization
        mid_slice = cam.shape[1] // 2
        return cam[0, mid_slice, :, :]
    
    def overlay_heatmap(self, image, heatmap, alpha=0.4):
        """
        Overlay heatmap on original image
        
        Args:
            image: Original image (H, W) or (H, W, 3)
            heatmap: Grad-CAM heatmap (H, W)
            alpha: Transparency factor
        
        Returns:
            Overlaid image
        """
        # Ensure image is in correct format
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # Resize heatmap to match image size
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        # Convert heatmap to colormap
        heatmap_colored = cv2.applyColorMap(
            (heatmap * 255).astype(np.uint8), 
            cv2.COLORMAP_JET
        )
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Overlay
        overlaid = (alpha * heatmap_colored + (1 - alpha) * image).astype(np.uint8)
        
        return overlaid

