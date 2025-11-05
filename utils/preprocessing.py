"""
Image preprocessing utilities for medical images
"""

import numpy as np
import cv2
from skimage import exposure
from PIL import Image
import torch
from torchvision import transforms


def preprocess_image(image_path, target_size=(256, 256), normalize=True):
    """
    Preprocess medical image for model inference
    
    Args:
        image_path: Path to image file
        target_size: Target size (H, W)
        normalize: Whether to normalize to [0, 1]
    
    Returns:
        Preprocessed image as numpy array
    """
    # Load image
    if isinstance(image_path, str):
        image = Image.open(image_path).convert('L')  # Convert to grayscale
        image = np.array(image)
    else:
        image = image_path
    
    # Resize
    image = cv2.resize(image, target_size[::-1])
    
    # Normalize
    if normalize:
        image = image.astype(np.float32) / 255.0
    else:
        image = image.astype(np.float32)
    
    return image


def normalize_image(image, method='min_max'):
    """
    Normalize image using different methods
    
    Args:
        image: Input image
        method: Normalization method ('min_max', 'z_score', 'histogram')
    
    Returns:
        Normalized image
    """
    if method == 'min_max':
        img_min = image.min()
        img_max = image.max()
        if img_max > img_min:
            normalized = (image - img_min) / (img_max - img_min)
        else:
            normalized = image
    elif method == 'z_score':
        mean = image.mean()
        std = image.std()
        if std > 0:
            normalized = (image - mean) / std
            normalized = (normalized - normalized.min()) / (normalized.max() - normalized.min())
        else:
            normalized = image
    elif method == 'histogram':
        normalized = exposure.equalize_hist(image)
    else:
        normalized = image
    
    return normalized


def to_tensor(image, add_batch_dim=True):
    """
    Convert image to PyTorch tensor
    
    Args:
        image: Input image (H, W) or (H, W, C)
        add_batch_dim: Whether to add batch dimension
    
    Returns:
        Tensor (B, C, H, W) or (C, H, W)
    """
    if len(image.shape) == 2:
        image = image[np.newaxis, ...]  # Add channel dimension
    
    if len(image.shape) == 3 and image.shape[-1] == 3:
        image = np.transpose(image, (2, 0, 1))  # HWC to CHW
    
    tensor = torch.from_numpy(image).float()
    
    if add_batch_dim:
        tensor = tensor.unsqueeze(0)
    
    return tensor


def preprocess_3d_volume(volume_path, target_size=(64, 256, 256)):
    """
    Preprocess 3D medical volume
    
    Args:
        volume_path: Path to 3D volume file
        target_size: Target size (D, H, W)
    
    Returns:
        Preprocessed volume as numpy array
    """
    # This is a placeholder - actual implementation would depend on file format
    # (e.g., NIfTI, DICOM, etc.)
    # For now, we'll assume it's already loaded as a numpy array
    
    if isinstance(volume_path, str):
        # Placeholder: In real implementation, load from NIfTI or DICOM
        volume = np.random.rand(*target_size)  # Replace with actual loading
    else:
        volume = volume_path
    
    # Normalize
    volume = volume.astype(np.float32)
    volume = (volume - volume.min()) / (volume.max() - volume.min() + 1e-8)
    
    return volume

