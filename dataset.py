"""
LUMEN - Dataset Module
Medical image preprocessing with MONAI and PyTorch Dataset
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import pandas as pd
from typing import Tuple, List, Optional
import SimpleITK as sitk

from monai.transforms import (
    Compose,
    LoadImage,
    EnsureChannelFirst,
    Spacing,
    ScaleIntensityRange,
    Resize,
    ToTensor,
    NormalizeIntensity,
)


class LungCTPreprocessor:
    """MONAI-based preprocessing pipeline for chest CT scans"""
    
    def __init__(self, target_size=(224, 224), target_spacing=(1.5, 1.5, 1.5)):
        self.target_size = target_size
        self.target_spacing = target_spacing
        
        # Lung window settings (HU units)
        self.lung_window_level = -600
        self.lung_window_width = 1500
        self.min_hu = self.lung_window_level - self.lung_window_width // 2
        self.max_hu = self.lung_window_level + self.lung_window_width // 2
        
        # MONAI transform pipeline
        self.transforms = Compose([
            LoadImage(image_only=True),
            EnsureChannelFirst(),
            Spacing(pixdim=target_spacing, mode='bilinear'),
            ScaleIntensityRange(
                a_min=self.min_hu,
                a_max=self.max_hu,
                b_min=0.0,
                b_max=1.0,
                clip=True
            ),
            Resize(spatial_size=(target_size[0], target_size[1], -1)),
            NormalizeIntensity(),
        ])
    
    def __call__(self, image_path):
        """Apply preprocessing pipeline"""
        # Load and preprocess
        img = self.transforms(image_path)
        
        # Take middle slice if 3D volume
        if img.ndim == 4:
            slice_idx = img.shape[-1] // 2
            img = img[..., slice_idx]
        
        # Ensure 3-channel for RGB models
        if img.shape[0] == 1:
            img = img.repeat(3, 1, 1)
        
        return img


class ChestCTDataset(Dataset):
    """PyTorch Dataset for multi-label chest CT classification"""
    
    def __init__(
        self,
        csv_file: str,
        image_dir: str,
        transform=None,
        target_size=(224, 224)
    ):
        """
        Args:
            csv_file: Path to CSV with columns [image_id, nodules, infections, fibrosis]
            image_dir: Directory containing CT images
            transform: Optional additional transforms
            target_size: Target image size (H, W)
        """
        self.df = pd.read_csv(csv_file)
        self.image_dir = Path(image_dir)
        self.target_size = target_size
        
        # Initialize preprocessor
        self.preprocessor = LungCTPreprocessor(target_size=target_size)
        self.transform = transform
        
        # Label columns
        self.label_columns = ['nodules', 'infections', 'fibrosis']
        
        print(f"Loaded {len(self.df)} samples from {csv_file}")
        print(f"Label distribution:")
        for col in self.label_columns:
            pos = self.df[col].sum()
            print(f"  {col}: {pos}/{len(self.df)} ({100*pos/len(self.df):.1f}%)")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        """Get image and labels"""
        row = self.df.iloc[idx]
        
        # Load image
        image_path = self.image_dir / row['image_id']
        
        # Preprocess with MONAI
        image = self.preprocessor(str(image_path))
        
        # Apply additional transforms if provided
        if self.transform:
            image = self.transform(image)
        
        # Get multi-label targets
        labels = torch.tensor([
            row['nodules'],
            row['infections'],
            row['fibrosis']
        ], dtype=torch.float32)
        
        return image, labels


class SimpleCTDataset(Dataset):
    """Simplified dataset for numpy arrays or simple image loading"""
    
    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        transform=None
    ):
        """
        Args:
            images: Numpy array of images (N, H, W) or (N, C, H, W)
            labels: Numpy array of labels (N, num_classes)
            transform: Optional transforms
        """
        self.images = images
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        
        # Ensure tensor format
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image).float()
        
        if not isinstance(label, torch.Tensor):
            label = torch.from_numpy(label).float()
        
        # Ensure channel dimension
        if image.ndim == 2:
            image = image.unsqueeze(0).repeat(3, 1, 1)
        elif image.ndim == 3 and image.shape[0] == 1:
            image = image.repeat(3, 1, 1)
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def create_dataloaders(
    train_csv: str,
    val_csv: str,
    image_dir: str,
    batch_size: int = 16,
    num_workers: int = 4,
    target_size: Tuple[int, int] = (224, 224)
) -> Tuple[DataLoader, DataLoader]:
    """Create training and validation dataloaders"""
    
    # Create datasets
    train_dataset = ChestCTDataset(
        csv_file=train_csv,
        image_dir=image_dir,
        target_size=target_size
    )
    
    val_dataset = ChestCTDataset(
        csv_file=val_csv,
        image_dir=image_dir,
        target_size=target_size
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


def create_dummy_data(num_samples=100, image_dir='data/images', csv_path='data/labels.csv'):
    """Create dummy data for testing"""
    Path(image_dir).mkdir(parents=True, exist_ok=True)
    
    # Generate random labels
    data = {
        'image_id': [],
        'nodules': [],
        'infections': [],
        'fibrosis': []
    }
    
    for i in range(num_samples):
        # Create dummy CT image
        img_array = np.random.randn(224, 224).astype(np.float32)
        img_path = Path(image_dir) / f'ct_{i:04d}.npy'
        np.save(img_path, img_array)
        
        # Random labels
        data['image_id'].append(f'ct_{i:04d}.npy')
        data['nodules'].append(np.random.randint(0, 2))
        data['infections'].append(np.random.randint(0, 2))
        data['fibrosis'].append(np.random.randint(0, 2))
    
    # Save CSV
    df = pd.DataFrame(data)
    df.to_csv(csv_path, index=False)
    print(f"Created dummy dataset: {num_samples} samples at {csv_path}")
    
    return csv_path, image_dir
