"""
Example usage script for MedVision-AI
Demonstrates how to use the models for inference
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from models import BrainTumorSegmentation, LungNoduleDetection, LiverLesionClassifier
from utils.preprocessing import preprocess_image, normalize_image, to_tensor
from utils.grad_cam import GradCAM
from utils.visualization import visualize_results, plot_heatmap


def example_brain_tumor_segmentation():
    """Example: Brain tumor segmentation"""
    print("=" * 60)
    print("Example: Brain Tumor Segmentation")
    print("=" * 60)
    
    # Create model
    model = BrainTumorSegmentation(in_channels=1, num_classes=4)
    model.eval()
    
    # Create dummy image (in practice, load from file)
    dummy_image = np.random.rand(256, 256).astype(np.float32)
    image_normalized = normalize_image(dummy_image)
    
    # Preprocess
    img_tensor = to_tensor(image_normalized, add_batch_dim=True)
    
    # Predict
    with torch.no_grad():
        output = model(img_tensor)
        prediction = torch.argmax(output, dim=1).numpy()[0]
    
    print(f"Segmentation complete. Shape: {prediction.shape}")
    print(f"Classes detected: {len(np.unique(prediction))}")
    
    # Generate Grad-CAM
    try:
        target_layer = model.dec3[0]
        grad_cam = GradCAM(model, target_layer)
        heatmap = grad_cam.generate_cam(img_tensor)
        
        # Visualize
        fig = visualize_results(
            dummy_image,
            prediction,
            mask=prediction,
            heatmap=heatmap,
            title="Brain Tumor Segmentation with Grad-CAM"
        )
        plt.show()
    except Exception as e:
        print(f"Grad-CAM visualization failed: {e}")
    
    print("\n")


def example_lung_nodule_detection():
    """Example: Lung nodule detection"""
    print("=" * 60)
    print("Example: Lung Nodule Detection")
    print("=" * 60)
    
    # Create model
    model = LungNoduleDetection(in_channels=1, num_classes=2)
    model.eval()
    
    # Create dummy 3D volume (in practice, load from DICOM/NIfTI)
    dummy_volume = np.random.rand(16, 256, 256).astype(np.float32)
    mid_slice = dummy_volume[8]  # Middle slice for visualization
    
    # Preprocess
    img_tensor = torch.from_numpy(dummy_volume).float().unsqueeze(0).unsqueeze(0)
    
    # Predict
    with torch.no_grad():
        cls_output, bbox_output = model(img_tensor)
        prediction = torch.argmax(cls_output, dim=1).numpy()[0]
        probabilities = torch.softmax(cls_output, dim=1).numpy()[0]
    
    print(f"Prediction: {'Nodule detected' if prediction == 1 else 'No nodule'}")
    print(f"Confidence: {probabilities[prediction]:.2%}")
    print(f"Bounding box: {bbox_output.numpy()[0]}")
    
    # Generate Grad-CAM
    try:
        target_layer = model.conv4.conv[0]
        grad_cam = GradCAM(model, target_layer)
        heatmap = grad_cam.generate_cam_3d(img_tensor)
        
        # Visualize
        fig = visualize_results(
            mid_slice,
            prediction,
            heatmap=heatmap,
            title="Lung Nodule Detection with Grad-CAM"
        )
        plt.show()
    except Exception as e:
        print(f"Grad-CAM visualization failed: {e}")
    
    print("\n")


def example_liver_lesion_classification():
    """Example: Liver lesion classification"""
    print("=" * 60)
    print("Example: Liver Lesion Classification")
    print("=" * 60)
    
    # Create model
    model = LiverLesionClassifier(num_classes=3, in_channels=1)
    model.eval()
    
    # Create dummy image (in practice, load from file)
    dummy_image = np.random.rand(256, 256).astype(np.float32)
    image_normalized = normalize_image(dummy_image)
    
    # Preprocess
    img_tensor = to_tensor(image_normalized, add_batch_dim=True)
    
    # Predict
    with torch.no_grad():
        output = model(img_tensor)
        prediction = torch.argmax(output, dim=1).numpy()[0]
        probabilities = torch.softmax(output, dim=1).numpy()[0]
    
    class_names = ['Benign', 'Malignant', 'Normal']
    print(f"Prediction: {class_names[prediction]}")
    print(f"Confidence: {probabilities[prediction]:.2%}")
    print(f"All probabilities: {dict(zip(class_names, probabilities))}")
    
    # Generate Grad-CAM
    try:
        target_layer = model.backbone.layer4[-1]
        grad_cam = GradCAM(model, target_layer)
        heatmap = grad_cam.generate_cam(img_tensor, class_idx=prediction)
        
        # Visualize
        fig = visualize_results(
            dummy_image,
            prediction,
            heatmap=heatmap,
            title="Liver Lesion Classification with Grad-CAM"
        )
        plt.show()
    except Exception as e:
        print(f"Grad-CAM visualization failed: {e}")
    
    print("\n")


def main():
    """Run all examples"""
    print("\n" + "=" * 60)
    print("MedVision-AI - Example Usage")
    print("=" * 60 + "\n")
    
    # Note: These examples use dummy data
    # In practice, replace with actual medical image loading
    
    example_brain_tumor_segmentation()
    example_lung_nodule_detection()
    example_liver_lesion_classification()
    
    print("=" * 60)
    print("All examples completed!")
    print("=" * 60)


if __name__ == '__main__':
    main()

