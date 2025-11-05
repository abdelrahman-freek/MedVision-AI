"""
Training script for MedVision-AI models
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from tqdm import tqdm

from models import BrainTumorSegmentation, LungNoduleDetection, LiverLesionClassifier


class MedicalImageDataset(Dataset):
    """Dummy dataset class for demonstration"""
    def __init__(self, data_dir, model_type, num_samples=100):
        self.data_dir = Path(data_dir)
        self.model_type = model_type
        self.num_samples = num_samples
        
        # Generate dummy data for demonstration
        # In real implementation, load actual medical images
        self.data = []
        for i in range(num_samples):
            if model_type == 'brain_tumor':
                # 2D image with segmentation mask
                img = np.random.rand(256, 256).astype(np.float32)
                mask = np.random.randint(0, 4, (256, 256)).astype(np.int64)
                self.data.append((img, mask))
            elif model_type == 'lung_nodule':
                # 3D volume with classification label
                img = np.random.rand(16, 256, 256).astype(np.float32)
                label = np.random.randint(0, 2)
                bbox = np.random.rand(6).astype(np.float32)
                self.data.append((img, label, bbox))
            elif model_type == 'liver_lesion':
                # 2D image with classification label
                img = np.random.rand(256, 256).astype(np.float32)
                label = np.random.randint(0, 3)
                self.data.append((img, label))
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return self.data[idx]


def train_brain_tumor(model, train_loader, val_loader, device, epochs=50, lr=0.001):
    """Train brain tumor segmentation model"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        for images, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            images = images.unsqueeze(1).to(device)  # Add channel dimension
            masks = masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.unsqueeze(1).to(device)
                masks = masks.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
        
        scheduler.step()
        
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"Train Loss: {train_loss/len(train_loader):.4f}")
        print(f"Val Loss: {val_loss/len(val_loader):.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_brain_tumor_model.pth')
            print("Saved best model")
        
        print("-" * 50)


def train_lung_nodule(model, train_loader, val_loader, device, epochs=50, lr=0.001):
    """Train lung nodule detection model"""
    cls_criterion = nn.CrossEntropyLoss()
    bbox_criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for images, labels, bboxes in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            images = images.unsqueeze(1).to(device)
            labels = labels.to(device)
            bboxes = bboxes.to(device)
            
            optimizer.zero_grad()
            cls_output, bbox_output = model(images)
            
            cls_loss = cls_criterion(cls_output, labels)
            bbox_loss = bbox_criterion(bbox_output, bboxes)
            loss = cls_loss + 0.1 * bbox_loss
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for images, labels, bboxes in val_loader:
                images = images.unsqueeze(1).to(device)
                labels = labels.to(device)
                bboxes = bboxes.to(device)
                
                cls_output, bbox_output = model(images)
                cls_loss = cls_criterion(cls_output, labels)
                bbox_loss = bbox_criterion(bbox_output, bboxes)
                loss = cls_loss + 0.1 * bbox_loss
                val_loss += loss.item()
        
        scheduler.step()
        
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"Train Loss: {train_loss/len(train_loader):.4f}")
        print(f"Val Loss: {val_loss/len(val_loader):.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_lung_nodule_model.pth')
            print("Saved best model")
        
        print("-" * 50)


def train_liver_lesion(model, train_loader, val_loader, device, epochs=50, lr=0.001):
    """Train liver lesion classification model"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        train_acc = 0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            images = images.unsqueeze(1).to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_acc += (outputs.argmax(dim=1) == labels).float().mean().item()
        
        model.eval()
        val_loss = 0
        val_acc = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.unsqueeze(1).to(device)
                labels = labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                val_acc += (outputs.argmax(dim=1) == labels).float().mean().item()
        
        scheduler.step()
        
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc/len(train_loader):.4f}")
        print(f"Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_acc/len(val_loader):.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_liver_lesion_model.pth')
            print("Saved best model")
        
        print("-" * 50)


def main():
    parser = argparse.ArgumentParser(description='Train MedVision-AI Models')
    parser.add_argument('--model', type=str, required=True,
                       choices=['brain_tumor', 'lung_nodule', 'liver_lesion'],
                       help='Model type to train')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Directory containing training data')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--device', type=str, default='cpu',
                       choices=['cpu', 'cuda'],
                       help='Device to train on')
    
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model
    if args.model == 'brain_tumor':
        model = BrainTumorSegmentation(in_channels=1, num_classes=4)
    elif args.model == 'lung_nodule':
        model = LungNoduleDetection(in_channels=1, num_classes=2)
    elif args.model == 'liver_lesion':
        model = LiverLesionClassifier(num_classes=3, in_channels=1)
    
    model.to(device)
    
    # Create datasets
    train_dataset = MedicalImageDataset(args.data_dir, args.model, num_samples=80)
    val_dataset = MedicalImageDataset(args.data_dir, args.model, num_samples=20)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Train
    print(f"Training {args.model} model...")
    if args.model == 'brain_tumor':
        train_brain_tumor(model, train_loader, val_loader, device, args.epochs, args.lr)
    elif args.model == 'lung_nodule':
        train_lung_nodule(model, train_loader, val_loader, device, args.epochs, args.lr)
    elif args.model == 'liver_lesion':
        train_liver_lesion(model, train_loader, val_loader, device, args.epochs, args.lr)
    
    print("Training complete!")


if __name__ == '__main__':
    main()

