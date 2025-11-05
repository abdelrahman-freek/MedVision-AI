"""
Visualization utilities for medical image analysis results
"""

import matplotlib.pyplot as plt
import numpy as np
import cv2


def visualize_results(image, prediction, mask=None, heatmap=None, title="Results"):
    """
    Visualize medical image analysis results
    
    Args:
        image: Original image (H, W)
        prediction: Model prediction
        mask: Segmentation mask (optional)
        heatmap: Grad-CAM heatmap (optional)
        title: Plot title
    """
    fig, axes = plt.subplots(1, 3 if mask is not None or heatmap is not None else 1, 
                             figsize=(15, 5))
    
    if not isinstance(axes, np.ndarray):
        axes = [axes]
    
    # Original image
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Segmentation mask
    if mask is not None:
        axes[1].imshow(mask, cmap='jet', alpha=0.5)
        axes[1].set_title('Segmentation Mask')
        axes[1].axis('off')
    
    # Heatmap
    if heatmap is not None:
        idx = 2 if mask is not None else 1
        axes[idx].imshow(heatmap, cmap='jet')
        axes[idx].set_title('Grad-CAM Heatmap')
        axes[idx].axis('off')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_heatmap(image, heatmap, alpha=0.4, save_path=None):
    """
    Plot heatmap overlay on image
    
    Args:
        image: Original image (H, W)
        heatmap: Grad-CAM heatmap (H, W)
        alpha: Transparency factor
        save_path: Path to save figure (optional)
    """
    # Normalize image
    if image.max() > 1:
        image = image / 255.0
    
    # Create overlay
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Original
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Heatmap overlay
    overlay = overlay_heatmap(image, heatmap, alpha)
    axes[1].imshow(overlay)
    axes[1].set_title('Grad-CAM Overlay')
    axes[1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def overlay_heatmap(image, heatmap, alpha=0.4):
    """Overlay heatmap on image"""
    if len(image.shape) == 2:
        image = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB) / 255.0
    
    heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    heatmap_colored = cv2.applyColorMap(
        (heatmap * 255).astype(np.uint8), 
        cv2.COLORMAP_JET
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB) / 255.0
    
    overlaid = alpha * heatmap_colored + (1 - alpha) * image
    return np.clip(overlaid, 0, 1)


def visualize_segmentation(image, mask, class_names=None):
    """
    Visualize segmentation results with class labels
    
    Args:
        image: Original image
        mask: Segmentation mask with class indices
        class_names: List of class names
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    axes[1].imshow(image, cmap='gray')
    axes[1].imshow(mask, cmap='jet', alpha=0.5)
    axes[1].set_title('Segmentation Overlay')
    axes[1].axis('off')
    
    plt.tight_layout()
    return fig

