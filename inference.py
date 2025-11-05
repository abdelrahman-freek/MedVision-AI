"""
Inference script for MedVision-AI
Run predictions on medical images with optional Grad-CAM visualization
"""

import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from models import BrainTumorSegmentation, LungNoduleDetection, LiverLesionClassifier
from utils.preprocessing import preprocess_image, to_tensor, normalize_image
from utils.grad_cam import GradCAM
from utils.visualization import visualize_results, plot_heatmap


def load_model(model_type, model_path=None, device='cpu'):
    """
    Load model based on type
    
    Args:
        model_type: Type of model ('brain_tumor', 'lung_nodule', 'liver_lesion')
        model_path: Path to model checkpoint (optional)
        device: Device to load model on
    
    Returns:
        Loaded model
    """
    if model_type == 'brain_tumor':
        model = BrainTumorSegmentation(in_channels=1, num_classes=4)
    elif model_type == 'lung_nodule':
        model = LungNoduleDetection(in_channels=1, num_classes=2)
    elif model_type == 'liver_lesion':
        model = LiverLesionClassifier(num_classes=3, in_channels=1)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    if model_path and Path(model_path).exists():
        checkpoint = torch.load(model_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"Loaded model from {model_path}")
    else:
        print("No model checkpoint provided. Using randomly initialized model.")
    
    model.to(device)
    model.eval()
    return model


def predict_brain_tumor(model, image, device='cpu', show_heatmap=False):
    """Predict brain tumor segmentation"""
    # Preprocess
    img_tensor = to_tensor(image, add_batch_dim=True).to(device)
    
    # Predict
    with torch.no_grad():
        output = model(img_tensor)
        prediction = torch.argmax(output, dim=1).cpu().numpy()[0]
        probabilities = torch.softmax(output, dim=1).cpu().numpy()[0]
    
    result = {
        'prediction': prediction,
        'probabilities': probabilities,
        'type': 'segmentation'
    }
    
    # Generate Grad-CAM if requested
    if show_heatmap:
        try:
            # Get the last decoder layer for Grad-CAM
            target_layer = model.dec3[0] if hasattr(model, 'dec3') else model.dec1[0]
            grad_cam = GradCAM(model, target_layer)
            heatmap = grad_cam.generate_cam(img_tensor)
            result['heatmap'] = heatmap
        except Exception as e:
            print(f"Warning: Could not generate Grad-CAM: {e}")
            result['heatmap'] = None
    else:
        result['heatmap'] = None
    
    return result


def predict_lung_nodule(model, image, device='cpu', show_heatmap=False):
    """Predict lung nodule detection"""
    # For 3D volumes, use middle slice for 2D visualization
    if len(image.shape) == 3:
        mid_slice = image.shape[0] // 2
        img_2d = image[mid_slice]
    else:
        img_2d = image
    
    # Preprocess for 3D (we'll use a simple approach for demo)
    if len(image.shape) == 2:
        # Expand to 3D for model
        img_3d = np.expand_dims(image, axis=0)
        img_3d = np.repeat(img_3d, 16, axis=0)  # Create 16 slices
    else:
        img_3d = image
    
    img_tensor = torch.from_numpy(img_3d).float().unsqueeze(0).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        cls_output, bbox_output = model(img_tensor)
        prediction = torch.argmax(cls_output, dim=1).cpu().numpy()[0]
        probabilities = torch.softmax(cls_output, dim=1).cpu().numpy()[0]
    
    result = {
        'prediction': prediction,
        'probabilities': probabilities,
        'bbox': bbox_output.cpu().numpy()[0],
        'type': 'detection'
    }
    
    # Generate Grad-CAM if requested
    if show_heatmap:
        try:
            target_layer = model.conv4.conv[0]
            grad_cam = GradCAM(model, target_layer)
            heatmap = grad_cam.generate_cam_3d(img_tensor)
            result['heatmap'] = heatmap
        except Exception as e:
            print(f"Warning: Could not generate Grad-CAM: {e}")
            result['heatmap'] = None
    else:
        result['heatmap'] = None
    
    return result


def predict_liver_lesion(model, image, device='cpu', show_heatmap=False):
    """Predict liver lesion classification"""
    # Preprocess
    img_tensor = to_tensor(image, add_batch_dim=True).to(device)
    
    # Predict
    with torch.no_grad():
        output = model(img_tensor)
        prediction = torch.argmax(output, dim=1).cpu().numpy()[0]
        probabilities = torch.softmax(output, dim=1).cpu().numpy()[0]
    
    class_names = ['Benign', 'Malignant', 'Normal']
    
    result = {
        'prediction': prediction,
        'class_name': class_names[prediction],
        'probabilities': probabilities,
        'type': 'classification'
    }
    
    # Generate Grad-CAM if requested
    if show_heatmap:
        try:
            target_layer = model.backbone.layer4[-1]
            grad_cam = GradCAM(model, target_layer)
            heatmap = grad_cam.generate_cam(img_tensor, class_idx=prediction)
            result['heatmap'] = heatmap
        except Exception as e:
            print(f"Warning: Could not generate Grad-CAM: {e}")
            result['heatmap'] = None
    else:
        result['heatmap'] = None
    
    return result


def main():
    parser = argparse.ArgumentParser(description='MedVision-AI Inference')
    parser.add_argument('--model', type=str, required=True,
                       choices=['brain_tumor', 'lung_nodule', 'liver_lesion'],
                       help='Model type to use')
    parser.add_argument('--image', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to model checkpoint')
    parser.add_argument('--output', type=str, default='./output',
                       help='Output directory for results')
    parser.add_argument('--show_heatmap', action='store_true',
                       help='Show Grad-CAM heatmap visualization')
    parser.add_argument('--device', type=str, default='cpu',
                       choices=['cpu', 'cuda'],
                       help='Device to run inference on')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = load_model(args.model, args.model_path, device)
    
    # Load and preprocess image
    image = preprocess_image(args.image, target_size=(256, 256))
    image_normalized = normalize_image(image)
    
    # Run inference
    print(f"Running inference with {args.model} model...")
    
    if args.model == 'brain_tumor':
        result = predict_brain_tumor(model, image_normalized, device, args.show_heatmap)
        print(f"Segmentation complete. Classes detected: {len(np.unique(result['prediction']))}")
    elif args.model == 'lung_nodule':
        result = predict_lung_nodule(model, image_normalized, device, args.show_heatmap)
        print(f"Prediction: {'Nodule detected' if result['prediction'] == 1 else 'No nodule'}")
        print(f"Confidence: {result['probabilities'][result['prediction']]:.2%}")
    elif args.model == 'liver_lesion':
        result = predict_liver_lesion(model, image_normalized, device, args.show_heatmap)
        print(f"Prediction: {result['class_name']}")
        print(f"Confidence: {result['probabilities'][result['prediction']]:.2%}")
    
    # Visualize results
    if result['type'] == 'segmentation':
        mask = result['prediction']
        fig = visualize_results(
            image, 
            result['prediction'],
            mask=mask,
            heatmap=result['heatmap'],
            title=f"{args.model.replace('_', ' ').title()} - Segmentation Results"
        )
    else:
        fig = visualize_results(
            image,
            result['prediction'],
            heatmap=result['heatmap'],
            title=f"{args.model.replace('_', ' ').title()} - Classification Results"
        )
    
    # Save results
    output_path = output_dir / f"{args.model}_results.png"
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Results saved to {output_path}")
    
    plt.show()


if __name__ == '__main__':
    main()

