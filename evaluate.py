"""
LUMEN - Evaluation Module
Comprehensive metrics for multi-label classification
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    multilabel_confusion_matrix,
    hamming_loss,
    jaccard_score
)
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from utils import get_device, load_checkpoint
from models import create_model


class Evaluator:
    """Evaluation manager for multi-label classification"""
    
    def __init__(self, model, device=None, threshold=0.5):
        self.model = model
        self.device = device if device else get_device()
        self.threshold = threshold
        self.class_names = ['Nodules', 'Infections', 'Fibrosis']
        
        self.model = self.model.to(self.device)
        self.model.eval()
    
    def predict(self, dataloader, return_probabilities=False):
        """Get predictions for entire dataset"""
        all_outputs = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(dataloader, desc='Predicting'):
                images = images.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                
                # Apply sigmoid to get probabilities
                probs = torch.sigmoid(outputs)
                
                all_outputs.append(probs.cpu())
                all_labels.append(labels.cpu())
        
        # Concatenate all batches
        all_outputs = torch.cat(all_outputs, dim=0).numpy()
        all_labels = torch.cat(all_labels, dim=0).numpy()
        
        if return_probabilities:
            return all_outputs, all_labels
        else:
            # Apply threshold
            predictions = (all_outputs > self.threshold).astype(int)
            return predictions, all_labels
    
    def evaluate(self, dataloader):
        """Comprehensive evaluation with multiple metrics"""
        
        # Get predictions and probabilities
        probs, labels = self.predict(dataloader, return_probabilities=True)
        predictions = (probs > self.threshold).astype(int)
        
        print(f"\n{'='*70}")
        print("EVALUATION RESULTS")
        print(f"{'='*70}\n")
        
        # Overall metrics
        print("Overall Metrics:")
        print("-" * 70)
        
        # Accuracy (exact match ratio)
        exact_match_ratio = accuracy_score(labels, predictions)
        print(f"Exact Match Ratio: {exact_match_ratio:.4f}")
        
        # Hamming Loss
        hamming = hamming_loss(labels, predictions)
        print(f"Hamming Loss: {hamming:.4f}")
        
        # Jaccard Score (Intersection over Union)
        jaccard = jaccard_score(labels, predictions, average='samples', zero_division=0)
        print(f"Jaccard Score (IoU): {jaccard:.4f}")
        
        print()
        
        # Per-class metrics
        print("Per-Class Metrics:")
        print("-" * 70)
        
        metrics = {}
        
        for i, class_name in enumerate(self.class_names):
            y_true = labels[:, i]
            y_pred = predictions[:, i]
            y_prob = probs[:, i]
            
            # Calculate metrics
            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            
            # AUC-ROC (if we have both positive and negative samples)
            try:
                auc = roc_auc_score(y_true, y_prob)
            except ValueError:
                auc = 0.0
            
            metrics[class_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'auc': auc
            }
            
            print(f"\n{class_name}:")
            print(f"  Accuracy:  {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall:    {recall:.4f}")
            print(f"  F1-Score:  {f1:.4f}")
            print(f"  AUC-ROC:   {auc:.4f}")
        
        # Macro-averaged metrics
        print("\n" + "-" * 70)
        print("Macro-Averaged Metrics:")
        print("-" * 70)
        
        macro_precision = precision_score(labels, predictions, average='macro', zero_division=0)
        macro_recall = recall_score(labels, predictions, average='macro', zero_division=0)
        macro_f1 = f1_score(labels, predictions, average='macro', zero_division=0)
        
        # Macro AUC
        try:
            macro_auc = roc_auc_score(labels, probs, average='macro')
        except ValueError:
            macro_auc = 0.0
        
        print(f"Macro Precision: {macro_precision:.4f}")
        print(f"Macro Recall:    {macro_recall:.4f}")
        print(f"Macro F1-Score:  {macro_f1:.4f}")
        print(f"Macro AUC-ROC:   {macro_auc:.4f}")
        
        # Micro-averaged metrics
        print("\n" + "-" * 70)
        print("Micro-Averaged Metrics:")
        print("-" * 70)
        
        micro_precision = precision_score(labels, predictions, average='micro', zero_division=0)
        micro_recall = recall_score(labels, predictions, average='micro', zero_division=0)
        micro_f1 = f1_score(labels, predictions, average='micro', zero_division=0)
        
        print(f"Micro Precision: {micro_precision:.4f}")
        print(f"Micro Recall:    {micro_recall:.4f}")
        print(f"Micro F1-Score:  {micro_f1:.4f}")
        
        print(f"\n{'='*70}\n")
        
        # Store all metrics
        results = {
            'overall': {
                'exact_match_ratio': exact_match_ratio,
                'hamming_loss': hamming,
                'jaccard_score': jaccard,
            },
            'per_class': metrics,
            'macro': {
                'precision': macro_precision,
                'recall': macro_recall,
                'f1': macro_f1,
                'auc': macro_auc
            },
            'micro': {
                'precision': micro_precision,
                'recall': micro_recall,
                'f1': micro_f1
            },
            'predictions': predictions,
            'probabilities': probs,
            'labels': labels
        }
        
        return results
    
    def plot_confusion_matrices(self, results, save_path=None):
        """Plot confusion matrices for each class"""
        
        labels = results['labels']
        predictions = results['predictions']
        
        # Get confusion matrices for all classes
        cm = multilabel_confusion_matrix(labels, predictions)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        for i, (class_name, ax) in enumerate(zip(self.class_names, axes)):
            sns.heatmap(
                cm[i],
                annot=True,
                fmt='d',
                cmap='Blues',
                ax=ax,
                cbar=True,
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive']
            )
            ax.set_title(f'{class_name}')
            ax.set_ylabel('True Label')
            ax.set_xlabel('Predicted Label')
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrices saved to {save_path}")
        
        plt.show()
        plt.close()
    
    def plot_metrics_comparison(self, results, save_path=None):
        """Plot bar chart comparing metrics across classes"""
        
        metrics_data = results['per_class']
        metric_names = ['accuracy', 'precision', 'recall', 'f1', 'auc']
        
        x = np.arange(len(self.class_names))
        width = 0.15
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for i, metric in enumerate(metric_names):
            values = [metrics_data[cls][metric] for cls in self.class_names]
            ax.bar(x + i * width, values, width, label=metric.upper())
        
        ax.set_xlabel('Classes')
        ax.set_ylabel('Score')
        ax.set_title('Per-Class Metrics Comparison')
        ax.set_xticks(x + width * 2)
        ax.set_xticklabels(self.class_names)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1.1])
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Metrics comparison saved to {save_path}")
        
        plt.show()
        plt.close()


def evaluate_model(
    model_path,
    dataloader,
    model_name='lungmaxvit',
    num_classes=3,
    threshold=0.5,
    save_dir='results'
):
    """Evaluate a single model from checkpoint"""
    
    # Load model
    model = create_model(model_name, num_classes=num_classes, pretrained=False)
    checkpoint = load_checkpoint(model_path, model)
    
    # Create evaluator
    evaluator = Evaluator(model, threshold=threshold)
    
    # Evaluate
    results = evaluator.evaluate(dataloader)
    
    # Plot results
    save_dir = Path(save_dir) / model_name
    save_dir.mkdir(parents=True, exist_ok=True)
    
    evaluator.plot_confusion_matrices(
        results,
        save_path=save_dir / 'confusion_matrices.png'
    )
    
    evaluator.plot_metrics_comparison(
        results,
        save_path=save_dir / 'metrics_comparison.png'
    )
    
    return results


def main():
    """Test evaluation with dummy data"""
    from train import create_dummy_dataloaders
    from utils import set_seed
    
    set_seed(42)
    
    # Create dummy data
    _, val_loader = create_dummy_dataloaders(num_train=100, num_val=50, batch_size=16)
    
    # Create model
    model = create_model('lungmaxvit', num_classes=3, pretrained=False)
    
    # Evaluate
    evaluator = Evaluator(model, threshold=0.5)
    results = evaluator.evaluate(val_loader)
    
    # Plot results
    evaluator.plot_confusion_matrices(results, save_path='results/confusion_matrices.png')
    evaluator.plot_metrics_comparison(results, save_path='results/metrics_comparison.png')
    
    print("\nEvaluation complete!")


if __name__ == '__main__':
    main()
