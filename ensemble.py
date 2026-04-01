"""
LUMEN - Ensemble Module
Ensemble inference by averaging predictions from multiple models
"""

import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import List, Dict

from utils import get_device, load_checkpoint
from models import create_model


class EnsemblePredictor:
    """Ensemble prediction by averaging probabilities from multiple models"""
    
    def __init__(
        self,
        models: List[torch.nn.Module],
        model_names: List[str],
        device=None,
        threshold=0.5
    ):
        """
        Args:
            models: List of PyTorch models
            model_names: List of model names (for logging)
            device: Device to run on
            threshold: Classification threshold (default 0.5)
        """
        self.models = models
        self.model_names = model_names
        self.device = device if device else get_device()
        self.threshold = threshold
        self.class_names = ['Nodules', 'Infections', 'Fibrosis']
        
        # Move all models to device and set to eval mode
        for model in self.models:
            model.to(self.device)
            model.eval()
        
        print(f"\n{'='*60}")
        print(f"Ensemble initialized with {len(models)} models:")
        for name in model_names:
            print(f"  - {name}")
        print(f"Threshold: {threshold}")
        print(f"Device: {self.device}")
        print(f"{'='*60}\n")
    
    def predict_single_image(self, image):
        """
        Predict for a single image
        
        Args:
            image: Tensor of shape (C, H, W) or (1, C, H, W)
        
        Returns:
            probs: Ensemble averaged probabilities
            predictions: Binary predictions
        """
        if image.ndim == 3:
            image = image.unsqueeze(0)
        
        image = image.to(self.device)
        
        all_probs = []
        
        with torch.no_grad():
            for model in self.models:
                # Get logits
                logits = model(image)
                
                # Convert to probabilities
                probs = torch.sigmoid(logits)
                all_probs.append(probs)
        
        # Stack and average probabilities
        all_probs = torch.stack(all_probs, dim=0)
        ensemble_probs = all_probs.mean(dim=0)
        
        # Apply threshold
        predictions = (ensemble_probs > self.threshold).float()
        
        return ensemble_probs.cpu().squeeze(), predictions.cpu().squeeze()
    
    def predict_batch(self, images):
        """
        Predict for a batch of images
        
        Args:
            images: Tensor of shape (B, C, H, W)
        
        Returns:
            probs: Ensemble averaged probabilities (B, num_classes)
            predictions: Binary predictions (B, num_classes)
        """
        images = images.to(self.device)
        
        all_probs = []
        
        with torch.no_grad():
            for model in self.models:
                # Get logits
                logits = model(images)
                
                # Convert to probabilities
                probs = torch.sigmoid(logits)
                all_probs.append(probs)
        
        # Stack and average probabilities
        all_probs = torch.stack(all_probs, dim=0)
        ensemble_probs = all_probs.mean(dim=0)
        
        # Apply threshold
        predictions = (ensemble_probs > self.threshold).float()
        
        return ensemble_probs.cpu(), predictions.cpu()
    
    def predict_dataloader(self, dataloader):
        """
        Predict for entire dataloader
        
        Args:
            dataloader: PyTorch DataLoader
        
        Returns:
            all_probs: All ensemble probabilities
            all_predictions: All binary predictions
            all_labels: All ground truth labels
        """
        all_probs = []
        all_predictions = []
        all_labels = []
        
        for images, labels in tqdm(dataloader, desc='Ensemble Prediction'):
            probs, predictions = self.predict_batch(images)
            
            all_probs.append(probs)
            all_predictions.append(predictions)
            all_labels.append(labels)
        
        # Concatenate all batches
        all_probs = torch.cat(all_probs, dim=0).numpy()
        all_predictions = torch.cat(all_predictions, dim=0).numpy()
        all_labels = torch.cat(all_labels, dim=0).numpy()
        
        return all_probs, all_predictions, all_labels
    
    def get_individual_predictions(self, dataloader):
        """
        Get predictions from each individual model separately
        
        Returns:
            dict: Predictions from each model
        """
        individual_results = {}
        
        for model, model_name in zip(self.models, self.model_names):
            print(f"\nGetting predictions from {model_name}...")
            
            all_probs = []
            all_labels = []
            
            with torch.no_grad():
                for images, labels in tqdm(dataloader, desc=model_name):
                    images = images.to(self.device)
                    
                    # Get predictions
                    logits = model(images)
                    probs = torch.sigmoid(logits)
                    
                    all_probs.append(probs.cpu())
                    all_labels.append(labels)
            
            all_probs = torch.cat(all_probs, dim=0).numpy()
            all_labels = torch.cat(all_labels, dim=0).numpy()
            all_predictions = (all_probs > self.threshold).astype(int)
            
            individual_results[model_name] = {
                'probabilities': all_probs,
                'predictions': all_predictions,
                'labels': all_labels
            }
        
        return individual_results
    
    def compare_models(self, dataloader):
        """
        Compare performance of individual models and ensemble
        """
        from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
        
        print(f"\n{'='*70}")
        print("MODEL COMPARISON")
        print(f"{'='*70}\n")
        
        # Get individual predictions
        individual_results = self.get_individual_predictions(dataloader)
        
        # Get ensemble predictions
        print("\nGetting ensemble predictions...")
        ensemble_probs, ensemble_preds, labels = self.predict_dataloader(dataloader)
        
        # Calculate metrics for each model
        results = {}
        
        print("\nIndividual Model Performance:")
        print("-" * 70)
        
        for model_name, data in individual_results.items():
            preds = data['predictions']
            probs = data['probabilities']
            
            # Calculate metrics
            accuracy = accuracy_score(labels.flatten(), preds.flatten())
            f1_macro = f1_score(labels, preds, average='macro', zero_division=0)
            
            try:
                auc_macro = roc_auc_score(labels, probs, average='macro')
            except ValueError:
                auc_macro = 0.0
            
            results[model_name] = {
                'accuracy': accuracy,
                'f1_macro': f1_macro,
                'auc_macro': auc_macro
            }
            
            print(f"\n{model_name}:")
            print(f"  Accuracy:    {accuracy:.4f}")
            print(f"  F1 (macro):  {f1_macro:.4f}")
            print(f"  AUC (macro): {auc_macro:.4f}")
        
        # Calculate ensemble metrics
        print("\n" + "-" * 70)
        print("Ensemble Performance:")
        print("-" * 70)
        
        ensemble_accuracy = accuracy_score(labels.flatten(), ensemble_preds.flatten())
        ensemble_f1_macro = f1_score(labels, ensemble_preds, average='macro', zero_division=0)
        
        try:
            ensemble_auc_macro = roc_auc_score(labels, ensemble_probs, average='macro')
        except ValueError:
            ensemble_auc_macro = 0.0
        
        results['ensemble'] = {
            'accuracy': ensemble_accuracy,
            'f1_macro': ensemble_f1_macro,
            'auc_macro': ensemble_auc_macro
        }
        
        print(f"\nEnsemble:")
        print(f"  Accuracy:    {ensemble_accuracy:.4f}")
        print(f"  F1 (macro):  {ensemble_f1_macro:.4f}")
        print(f"  AUC (macro): {ensemble_auc_macro:.4f}")
        
        print(f"\n{'='*70}\n")
        
        return results


def load_ensemble_from_checkpoints(
    checkpoint_paths: Dict[str, str],
    num_classes=3,
    device=None,
    threshold=0.5
):
    """
    Load ensemble from checkpoint files
    
    Args:
        checkpoint_paths: Dict mapping model names to checkpoint paths
                         e.g. {'lungmaxvit': 'path/to/checkpoint.pth', ...}
        num_classes: Number of output classes
        device: Device to load models on
        threshold: Classification threshold
    
    Returns:
        EnsemblePredictor instance
    """
    models = []
    model_names = []
    
    for model_name, checkpoint_path in checkpoint_paths.items():
        print(f"Loading {model_name} from {checkpoint_path}...")
        
        # Create model
        model = create_model(model_name, num_classes=num_classes, pretrained=False)
        
        # Load checkpoint
        load_checkpoint(checkpoint_path, model)
        
        models.append(model)
        model_names.append(model_name)
    
    # Create ensemble
    ensemble = EnsemblePredictor(
        models=models,
        model_names=model_names,
        device=device,
        threshold=threshold
    )
    
    return ensemble


def create_ensemble(num_classes=3, pretrained=True, device=None, threshold=0.5):
    """
    Create ensemble with all three models (for testing without checkpoints)
    
    Args:
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        device: Device to load models on
        threshold: Classification threshold
    
    Returns:
        EnsemblePredictor instance
    """
    model_names = ['lungmaxvit', 'efficientnet', 'densenet']
    models = []
    
    for model_name in model_names:
        print(f"Creating {model_name}...")
        model = create_model(model_name, num_classes=num_classes, pretrained=pretrained)
        models.append(model)
    
    ensemble = EnsemblePredictor(
        models=models,
        model_names=model_names,
        device=device,
        threshold=threshold
    )
    
    return ensemble


def main():
    """Test ensemble with dummy data"""
    from train import create_dummy_dataloaders
    from utils import set_seed
    
    set_seed(42)
    
    # Create dummy data
    _, val_loader = create_dummy_dataloaders(num_train=100, num_val=50, batch_size=16)
    
    # Create ensemble (without pretrained weights for speed)
    ensemble = create_ensemble(num_classes=3, pretrained=False, threshold=0.5)
    
    # Get predictions
    probs, predictions, labels = ensemble.predict_dataloader(val_loader)
    
    print(f"\nEnsemble predictions shape: {predictions.shape}")
    print(f"Sample predictions:\n{predictions[:5]}")
    print(f"Sample probabilities:\n{probs[:5]}")
    
    # Compare models
    results = ensemble.compare_models(val_loader)
    
    print("\nEnsemble test complete!")


if __name__ == '__main__':
    main()
