# MedVision-AI – Medical MRI/CT Image Analyzer

A comprehensive deep learning-based medical imaging analysis framework for detecting tumors and organ abnormalities from MRI/CT images. This project provides state-of-the-art models for brain tumor segmentation, lung nodule detection, and liver lesion classification, with built-in explainability features using Grad-CAM.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## 🎯 Features

- **🧠 Brain Tumor Segmentation**: Automatic pixel-level segmentation of brain tumors from MRI scans using U-Net architecture
- **🫁 Lung Nodule Detection**: 3D CNN-based detection and localization of lung nodules from CT scans with bounding box regression
- **🫀 Liver Lesion Classification**: ResNet-based classification of liver lesions (Benign/Malignant/Normal) from CT/MRI images
- **📊 Explainability**: Grad-CAM (Gradient-weighted Class Activation Mapping) heatmaps to visualize model attention and decision-making
- **🔧 Easy-to-Use**: Simple command-line interface for inference and training
- **📈 Comprehensive**: Complete training pipeline with validation and model checkpointing

## 📁 Project Structure

```
MedVision-AI/
├── models/                          # Model architectures
│   ├── __init__.py
│   ├── brain_tumor_segmentation.py  # U-Net for brain tumor segmentation
│   ├── lung_nodule_detection.py      # 3D CNN for lung nodule detection
│   └── liver_lesion_classification.py # ResNet for liver lesion classification
├── utils/                            # Utility functions
│   ├── __init__.py
│   ├── grad_cam.py                   # Grad-CAM implementation
│   ├── visualization.py              # Visualization utilities
│   └── preprocessing.py              # Image preprocessing functions
├── inference.py                      # Main inference script
├── train.py                         # Training script
├── example_usage.py                 # Example usage demonstrations
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
└── .gitignore                       # Git ignore rules
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for training, optional for inference)

### Setup

1. **Clone the repository:**
```bash
git clone <repository-url>
cd MedVision-AI
```

2. **Create a virtual environment (recommended):**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

### Verify Installation

Run the example script to verify everything is working:
```bash
python example_usage.py
```

## 📖 Usage

### Inference

Run inference on medical images with the following command:

```bash
python inference.py --model <model_type> --image <image_path> [options]
```

#### Examples

**Brain Tumor Segmentation:**
```bash
python inference.py --model brain_tumor --image data/brain_mri.png --output results/ --show_heatmap
```

**Lung Nodule Detection:**
```bash
python inference.py --model lung_nodule --image data/lung_ct.nii.gz --output results/ --show_heatmap
```

**Liver Lesion Classification:**
```bash
python inference.py --model liver_lesion --image data/liver_ct.png --output results/ --show_heatmap
```

#### Inference Options

| Option | Description | Required | Default |
|--------|-------------|----------|---------|
| `--model` | Model type: `brain_tumor`, `lung_nodule`, or `liver_lesion` | Yes | - |
| `--image` | Path to input image file | Yes | - |
| `--model_path` | Path to trained model checkpoint (.pth file) | No | None (uses random weights) |
| `--output` | Output directory for results | No | `./output` |
| `--show_heatmap` | Generate and display Grad-CAM heatmap | No | False |
| `--device` | Device to run inference on: `cpu` or `cuda` | No | `cpu` |

### Training

Train models on your own dataset:

```bash
python train.py --model <model_type> --data_dir <data_directory> [options]
```

#### Training Examples

**Train Brain Tumor Segmentation Model:**
```bash
python train.py --model brain_tumor --data_dir data/brain_tumor_dataset/ --epochs 100 --batch_size 8 --lr 0.001 --device cuda
```

**Train Lung Nodule Detection Model:**
```bash
python train.py --model lung_nodule --data_dir data/lung_nodule_dataset/ --epochs 50 --batch_size 4 --lr 0.0001
```

**Train Liver Lesion Classification Model:**
```bash
python train.py --model liver_lesion --data_dir data/liver_lesion_dataset/ --epochs 80 --batch_size 16 --lr 0.001
```

#### Training Options

| Option | Description | Required | Default |
|--------|-------------|----------|---------|
| `--model` | Model type to train | Yes | - |
| `--data_dir` | Directory containing training data | Yes | - |
| `--epochs` | Number of training epochs | No | 50 |
| `--batch_size` | Batch size for training | No | 8 |
| `--lr` | Learning rate | No | 0.001 |
| `--device` | Device to train on: `cpu` or `cuda` | No | `cpu` |

### Python API

You can also use the models programmatically:

```python
import torch
from models import BrainTumorSegmentation
from utils.preprocessing import preprocess_image, to_tensor
from utils.grad_cam import GradCAM

# Load model
model = BrainTumorSegmentation(in_channels=1, num_classes=4)
model.load_state_dict(torch.load('best_brain_tumor_model.pth'))
model.eval()

# Preprocess image
image = preprocess_image('path/to/image.png')
img_tensor = to_tensor(image)

# Run inference
with torch.no_grad():
    output = model(img_tensor)
    prediction = torch.argmax(output, dim=1)

# Generate Grad-CAM
target_layer = model.dec3[0]
grad_cam = GradCAM(model, target_layer)
heatmap = grad_cam.generate_cam(img_tensor)
```

## 🏗️ Model Architectures

### 1. Brain Tumor Segmentation (U-Net)

- **Architecture**: U-Net with encoder-decoder structure
- **Input**: 2D grayscale MRI images (256x256)
- **Output**: Segmentation mask with 4 classes (Background, Edema, Non-enhancing tumor, Enhancing tumor)
- **Features**: Skip connections, batch normalization, transposed convolutions

### 2. Lung Nodule Detection (3D CNN)

- **Architecture**: 3D Convolutional Neural Network
- **Input**: 3D CT volume (Dx256x256)
- **Output**: 
  - Classification: Nodule present/absent
  - Bounding box: 6D coordinates (x, y, z, width, height, depth)
- **Features**: Multi-task learning, 3D convolutions, global average pooling

### 3. Liver Lesion Classification (ResNet)

- **Architecture**: ResNet-18 based classifier
- **Input**: 2D grayscale CT/MRI images (256x256)
- **Output**: Classification probabilities (Benign, Malignant, Normal)
- **Features**: Transfer learning, dropout regularization, adaptive pooling

## 🔍 Explainability with Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) provides visual explanations by highlighting the regions in the input image that are most important for the model's prediction.

### How it Works

1. Forward pass generates feature maps
2. Backward pass computes gradients w.r.t. target class
3. Weights are computed by global average pooling of gradients
4. Heatmap is generated by weighted combination of feature maps

### Usage

```python
from utils.grad_cam import GradCAM

# Initialize Grad-CAM
target_layer = model.layer4[-1]  # Choose appropriate layer
grad_cam = GradCAM(model, target_layer)

# Generate heatmap
heatmap = grad_cam.generate_cam(image_tensor, class_idx=predicted_class)

# Overlay on original image
overlaid = grad_cam.overlay_heatmap(original_image, heatmap, alpha=0.4)
```

## 📊 Supported Image Formats

- **2D Images**: PNG, JPEG, TIFF (for brain tumor and liver lesion models)
- **3D Volumes**: NIfTI (.nii, .nii.gz), DICOM series (for lung nodule model)

## 🎨 Visualization

The project includes comprehensive visualization tools:

- Segmentation overlays
- Grad-CAM heatmaps
- Classification results with confidence scores
- Bounding box visualizations (for lung nodule detection)

Example output visualization:
```python
from utils.visualization import visualize_results, plot_heatmap

fig = visualize_results(
    original_image,
    prediction,
    mask=segmentation_mask,
    heatmap=gradcam_heatmap,
    title="Analysis Results"
)
```

## 📝 Data Format

### Training Data Structure

For each model type, organize your data as follows:

**Brain Tumor Segmentation:**
```
brain_tumor_dataset/
├── images/
│   ├── image_001.png
│   ├── image_002.png
│   └── ...
└── masks/
    ├── mask_001.png
    ├── mask_002.png
    └── ...
```

**Lung Nodule Detection:**
```
lung_nodule_dataset/
├── volumes/
│   ├── volume_001.nii.gz
│   ├── volume_002.nii.gz
│   └── ...
└── annotations/
    ├── volume_001.json  # Contains labels and bounding boxes
    └── ...
```

**Liver Lesion Classification:**
```
liver_lesion_dataset/
├── benign/
│   ├── image_001.png
│   └── ...
├── malignant/
│   ├── image_001.png
│   └── ...
└── normal/
    ├── image_001.png
    └── ...
```

## 🛠️ Customization

### Adding New Models

1. Create a new model file in `models/`
2. Inherit from `nn.Module`
3. Implement `forward()` method
4. Optionally implement `get_features()` for Grad-CAM
5. Add to `models/__init__.py`

### Custom Preprocessing

Modify `utils/preprocessing.py` to add custom preprocessing steps:
- Normalization methods
- Data augmentation
- Format conversions

## 🐛 Troubleshooting

### Common Issues

**Issue**: CUDA out of memory
- **Solution**: Reduce batch size or use CPU

**Issue**: Model checkpoint not found
- **Solution**: Ensure model path is correct, or train a model first

**Issue**: Image format not supported
- **Solution**: Convert images to supported formats (PNG, JPEG, NIfTI)

**Issue**: Grad-CAM not working
- **Solution**: Ensure target layer is correctly specified and model is in eval mode

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## ⚠️ Disclaimer

**IMPORTANT**: This project is designed for **research and educational purposes only**. 

- **NOT INTENDED FOR CLINICAL USE**: The models have not been validated for clinical diagnosis
- **NO WARRANTY**: No medical advice or diagnosis is provided
- **VALIDATION REQUIRED**: Any clinical use requires proper validation, regulatory approval, and compliance with medical device regulations
- **USE AT YOUR OWN RISK**: Users are solely responsible for any consequences of using this software

The authors and contributors are not liable for any damages or medical issues arising from the use of this software.

## 🙏 Acknowledgments

- U-Net architecture: [Ronneberger et al. (2015)](https://arxiv.org/abs/1505.04597)
- Grad-CAM: [Selvaraju et al. (2017)](https://arxiv.org/abs/1610.02391)
- ResNet: [He et al. (2016)](https://arxiv.org/abs/1512.03385)

## 📧 Contact

For questions, issues, or contributions, please open an issue on GitHub.

## 📈 Future Enhancements

- [ ] Support for more medical imaging modalities
- [ ] Additional model architectures (Transformer-based models)
- [ ] Integration with DICOM viewers
- [ ] Web-based interface
- [ ] REST API for deployment
- [ ] Multi-modal fusion
- [ ] Active learning pipeline

---

**Made with ❤️ for medical imaging research**

