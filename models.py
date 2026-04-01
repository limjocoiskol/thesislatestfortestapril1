"""
LUMEN - Model Architectures
Hybrid CNN models for multi-label pulmonary abnormality detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torchvision import models


class SqueezeExcitation(nn.Module):
    """Squeeze-and-Excitation block for channel attention"""
    
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, in_channels // reduction, bias=False)
        self.fc2 = nn.Linear(in_channels // reduction, in_channels, bias=False)
    
    def forward(self, x):
        batch_size, channels, _, _ = x.size()
        
        # Squeeze: global average pooling
        squeeze = F.adaptive_avg_pool2d(x, 1).view(batch_size, channels)
        
        # Excitation
        excitation = self.fc1(squeeze)
        excitation = F.relu(excitation, inplace=True)
        excitation = self.fc2(excitation)
        excitation = torch.sigmoid(excitation).view(batch_size, channels, 1, 1)
        
        # Scale
        return x * excitation.expand_as(x)


class CNNStem(nn.Module):
    """Custom CNN stem for initial feature extraction"""
    
    def __init__(self, in_channels=3, out_channels=64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
    
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.maxpool(x)
        return x


class LungMaxViT(nn.Module):
    """
    Custom hybrid model combining:
    - CNN stem for initial feature extraction
    - Squeeze-and-Excitation for channel attention
    - MaxViT backbone from timm
    - Custom classifier head
    """
    
    def __init__(self, num_classes=3, pretrained=True, dropout=0.3):
        super().__init__()
        
        # CNN stem
        self.stem = CNNStem(in_channels=3, out_channels=64)
        
        # Squeeze-and-Excitation
        self.se = SqueezeExcitation(in_channels=64, reduction=16)
        
        # MaxViT backbone from timm
        self.backbone = timm.create_model(
            'maxvit_tiny_tf_224',
            pretrained=pretrained,
            num_classes=0,  # Remove classifier
            global_pool=''  # Remove global pooling
        )
        
        # Get feature dimension
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            features = self.backbone(dummy_input)
            if isinstance(features, (list, tuple)):
                features = features[-1]
            self.feature_dim = features.shape[1]
        
        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes)
        )
        
        print(f"LungMaxViT initialized with {self.feature_dim} features")
    
    def forward(self, x):
        # Process through stem
        x_stem = self.stem(x)
        
        # Apply SE attention
        x_se = self.se(x_stem)
        
        # Resize to match backbone input if needed
        if x_se.shape[-2:] != (224, 224):
            x_input = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        else:
            x_input = x
        
        # MaxViT backbone
        features = self.backbone(x_input)
        
        # Handle different output formats
        if isinstance(features, (list, tuple)):
            features = features[-1]
        
        # Classifier
        output = self.classifier(features)
        
        return output
    
    def get_features(self, x):
        """Extract features for Grad-CAM"""
        x_stem = self.stem(x)
        x_se = self.se(x_stem)
        
        if x_se.shape[-2:] != (224, 224):
            x_input = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        else:
            x_input = x
        
        features = self.backbone(x_input)
        
        if isinstance(features, (list, tuple)):
            features = features[-1]
        
        return features


class EfficientNetModel(nn.Module):
    """EfficientNet-B0 for multi-label classification"""
    
    def __init__(self, num_classes=3, pretrained=True, dropout=0.3):
        super().__init__()
        
        # Load pretrained EfficientNet from timm
        self.backbone = timm.create_model(
            'efficientnet_b0',
            pretrained=pretrained,
            num_classes=0,
            global_pool=''
        )
        
        # Get feature dimension
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            features = self.backbone(dummy_input)
            if isinstance(features, (list, tuple)):
                features = features[-1]
            self.feature_dim = features.shape[1]
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes)
        )
        
        print(f"EfficientNet initialized with {self.feature_dim} features")
    
    def forward(self, x):
        features = self.backbone(x)
        
        if isinstance(features, (list, tuple)):
            features = features[-1]
        
        output = self.classifier(features)
        return output
    
    def get_features(self, x):
        """Extract features for Grad-CAM"""
        features = self.backbone(x)
        
        if isinstance(features, (list, tuple)):
            features = features[-1]
        
        return features


class DenseNetModel(nn.Module):
    """DenseNet-121 for multi-label classification"""
    
    def __init__(self, num_classes=3, pretrained=True, dropout=0.3):
        super().__init__()
        
        # Load pretrained DenseNet
        densenet = models.densenet121(pretrained=pretrained)
        
        # Remove classifier
        self.backbone = nn.Sequential(*list(densenet.children())[:-1])
        
        # Get feature dimension
        self.feature_dim = densenet.classifier.in_features
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes)
        )
        
        print(f"DenseNet initialized with {self.feature_dim} features")
    
    def forward(self, x):
        features = self.backbone(x)
        output = self.classifier(features)
        return output
    
    def get_features(self, x):
        """Extract features for Grad-CAM"""
        return self.backbone(x)


def create_model(model_name='lungmaxvit', num_classes=3, pretrained=True, dropout=0.3):
    """Factory function to create models"""
    
    model_name = model_name.lower()
    
    if model_name == 'lungmaxvit':
        model = LungMaxViT(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
    elif model_name == 'efficientnet':
        model = EfficientNetModel(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
    elif model_name == 'densenet':
        model = DenseNetModel(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model


def test_models():
    """Test model forward pass"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 2
    
    models_to_test = ['lungmaxvit', 'efficientnet', 'densenet']
    
    for model_name in models_to_test:
        print(f"\n{'='*50}")
        print(f"Testing {model_name}")
        print('='*50)
        
        model = create_model(model_name, num_classes=3, pretrained=False)
        model = model.to(device)
        model.eval()
        
        # Test forward pass
        dummy_input = torch.randn(batch_size, 3, 224, 224).to(device)
        
        with torch.no_grad():
            output = model(dummy_input)
            print(f"Input shape: {dummy_input.shape}")
            print(f"Output shape: {output.shape}")
            print(f"Output range: [{output.min().item():.3f}, {output.max().item():.3f}]")
            
            # Test feature extraction
            features = model.get_features(dummy_input)
            print(f"Features shape: {features.shape}")
        
        # Count parameters
        num_params = sum(p.numel() for p in model.parameters())
        num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {num_params:,}")
        print(f"Trainable parameters: {num_trainable:,}")


if __name__ == '__main__':
    test_models()
