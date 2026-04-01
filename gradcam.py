"""
LUMEN - Grad-CAM Module
Gradient-weighted Class Activation Mapping for explainability
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, Tuple

from utils import get_device


class GradCAM:
    """Grad-CAM implementation for CNN models"""
    
    def __init__(self, model, target_layer, device=None):
        """
        Args:
            model: PyTorch model
            target_layer: Layer to compute gradients on (typically last conv layer)
            device: Device to run on
        """
        self.model = model
        self.target_layer = target_layer
        self.device = device if device else get_device()
        
        self.model.to(self.device)
        self.model.eval()
        
        # Hooks for gradients and activations
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)
    
    def _save_activation(self, module, input, output):
        """Hook to save forward activation"""
        self.activations = output.detach()
    
    def _save_gradient(self, module, grad_input, grad_output):
        """Hook to save backward gradient"""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, image, class_idx=None):
        """
        Generate Grad-CAM heatmap
        
        Args:
            image: Input image tensor (1, C, H, W)
            class_idx: Target class index (if None, use predicted class)
        
        Returns:
            cam: Grad-CAM heatmap (H, W)
            prediction: Model prediction
        """
        image = image.to(self.device)
        
        # Forward pass
        output = self.model(image)
        
        # Get prediction
        prediction = torch.sigmoid(output).cpu().detach()
        
        # If class_idx not specified, use the class with highest probability
        if class_idx is None:
            class_idx = prediction.argmax(dim=1).item()
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass for target class
        one_hot = torch.zeros_like(output)
        one_hot[0, class_idx] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Get gradients and activations
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Calculate weights (global average pooling of gradients)
        weights = gradients.mean(dim=(1, 2))  # (C,)
        
        # Compute weighted combination
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=self.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # Apply ReLU
        cam = F.relu(cam)
        
        # Normalize to [0, 1]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        
        return cam.cpu().numpy(), prediction.numpy()
    
    def overlay_heatmap(
        self,
        image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.5,
        colormap: int = cv2.COLORMAP_JET
    ) -> np.ndarray:
        """
        Overlay heatmap on image
        
        Args:
            image: Original image (H, W, C) or (H, W) in range [0, 1]
            heatmap: Grad-CAM heatmap (H, W) in range [0, 1]
            alpha: Blending factor
            colormap: OpenCV colormap
        
        Returns:
            overlay: Blended image with heatmap
        """
        # Ensure image is in correct format
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        
        # Normalize image to [0, 255]
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        
        # Resize heatmap to image size
        heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        # Convert heatmap to RGB
        heatmap_colored = cv2.applyColorMap(
            (heatmap_resized * 255).astype(np.uint8),
            colormap
        )
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Blend images
        overlay = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
        
        return overlay
    
    def visualize(
        self,
        image: torch.Tensor,
        class_idx: Optional[int] = None,
        save_path: Optional[str] = None,
        class_names: Optional[list] = None
    ):
        """
        Generate and visualize Grad-CAM
        
        Args:
            image: Input image tensor (C, H, W) or (1, C, H, W)
            class_idx: Target class index
            save_path: Path to save visualization
            class_names: List of class names for labeling
        """
        if image.ndim == 3:
            image = image.unsqueeze(0)
        
        # Generate CAM
        cam, prediction = self.generate_cam(image, class_idx)
        
        # Convert image to numpy
        img_np = image.squeeze().cpu().numpy()
        
        # Convert to (H, W, C) if needed
        if img_np.shape[0] == 3:
            img_np = np.transpose(img_np, (1, 2, 0))
        elif img_np.shape[0] == 1:
            img_np = img_np.squeeze(0)
        
        # Normalize to [0, 1]
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
        
        # Create overlay
        overlay = self.overlay_heatmap(img_np, cam, alpha=0.5)
        
        # Plot
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        if img_np.ndim == 2:
            axes[0].imshow(img_np, cmap='gray')
        else:
            axes[0].imshow(img_np)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Heatmap
        axes[1].imshow(cam, cmap='jet')
        axes[1].set_title('Grad-CAM Heatmap')
        axes[1].axis('off')
        
        # Overlay
        axes[2].imshow(overlay)
        
        # Add prediction to title
        if class_names and class_idx is not None:
            title = f'Overlay - {class_names[class_idx]}'
        elif class_idx is not None:
            title = f'Overlay - Class {class_idx}'
        else:
            title = 'Overlay'
        
        # Add prediction values
        pred_str = ', '.join([f'{p:.3f}' for p in prediction.squeeze()])
        title += f'\nPredictions: [{pred_str}]'
        
        axes[2].set_title(title)
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        plt.show()
        plt.close()


class MultiModelGradCAM:
    """Grad-CAM for multiple models in ensemble"""
    
    def __init__(self, models_dict, device=None):
        """
        Args:
            models_dict: Dict mapping model names to (model, target_layer) tuples
            device: Device to run on
        """
        self.gradcam_dict = {}
        self.device = device if device else get_device()
        self.class_names = ['Nodules', 'Infections', 'Fibrosis']
        
        for model_name, (model, target_layer) in models_dict.items():
            self.gradcam_dict[model_name] = GradCAM(model, target_layer, device)
        
        print(f"MultiModelGradCAM initialized with {len(self.gradcam_dict)} models")
    
    def visualize_all_models(
        self,
        image: torch.Tensor,
        class_idx: int = 0,
        save_dir: Optional[str] = None
    ):
        """
        Generate Grad-CAM for all models
        
        Args:
            image: Input image tensor
            class_idx: Target class index
            save_dir: Directory to save visualizations
        """
        if image.ndim == 3:
            image = image.unsqueeze(0)
        
        num_models = len(self.gradcam_dict)
        fig, axes = plt.subplots(num_models, 3, figsize=(15, 5 * num_models))
        
        if num_models == 1:
            axes = axes.reshape(1, -1)
        
        for idx, (model_name, gradcam) in enumerate(self.gradcam_dict.items()):
            # Generate CAM
            cam, prediction = gradcam.generate_cam(image, class_idx)
            
            # Convert image to numpy
            img_np = image.squeeze().cpu().numpy()
            if img_np.shape[0] == 3:
                img_np = np.transpose(img_np, (1, 2, 0))
            elif img_np.shape[0] == 1:
                img_np = img_np.squeeze(0)
            
            img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
            
            # Create overlay
            overlay = gradcam.overlay_heatmap(img_np, cam, alpha=0.5)
            
            # Plot
            if img_np.ndim == 2:
                axes[idx, 0].imshow(img_np, cmap='gray')
            else:
                axes[idx, 0].imshow(img_np)
            axes[idx, 0].set_title(f'{model_name} - Original')
            axes[idx, 0].axis('off')
            
            axes[idx, 1].imshow(cam, cmap='jet')
            axes[idx, 1].set_title(f'{model_name} - Heatmap')
            axes[idx, 1].axis('off')
            
            axes[idx, 2].imshow(overlay)
            pred_str = ', '.join([f'{p:.3f}' for p in prediction.squeeze()])
            axes[idx, 2].set_title(f'{model_name} - Overlay\n[{pred_str}]')
            axes[idx, 2].axis('off')
        
        plt.suptitle(f'Grad-CAM Comparison - {self.class_names[class_idx]}', fontsize=16, y=0.995)
        plt.tight_layout()
        
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            save_path = Path(save_dir) / f'gradcam_all_class_{class_idx}.png'
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Multi-model visualization saved to {save_path}")
        
        plt.show()
        plt.close()


def get_target_layer(model, model_name):
    """
    Get target layer for Grad-CAM based on model architecture
    
    Args:
        model: PyTorch model
        model_name: Name of the model
    
    Returns:
        target_layer: Layer to compute Grad-CAM on
    """
    model_name = model_name.lower()
    
    if model_name == 'lungmaxvit':
        # For LungMaxViT, use last layer of backbone
        return model.backbone.stages[-1]
    elif model_name == 'efficientnet':
        # For EfficientNet, use last conv layer
        return model.backbone.conv_head
    elif model_name == 'densenet':
        # For DenseNet, use last dense block
        return model.backbone[-1]
    else:
        raise ValueError(f"Unknown model: {model_name}")


def main():
    """Test Grad-CAM with dummy data"""
    from models import create_model
    from utils import set_seed
    
    set_seed(42)
    
    # Create dummy image
    dummy_image = torch.randn(1, 3, 224, 224)
    
    # Test with LungMaxViT
    print("Testing Grad-CAM with LungMaxViT...")
    model = create_model('lungmaxvit', num_classes=3, pretrained=False)
    target_layer = get_target_layer(model, 'lungmaxvit')
    
    gradcam = GradCAM(model, target_layer)
    gradcam.visualize(
        dummy_image,
        class_idx=0,
        save_path='results/gradcam_test.png',
        class_names=['Nodules', 'Infections', 'Fibrosis']
    )
    
    print("\nGrad-CAM test complete!")


if __name__ == '__main__':
    main()
