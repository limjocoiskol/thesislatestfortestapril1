"""
LUMEN - Training Module
Complete training pipeline with mixed precision, validation, and checkpointing
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
from tqdm import tqdm
import time

from utils import set_seed, get_device, save_checkpoint, AverageMeter, ensure_dir
from models import create_model
from dataset import create_dataloaders, SimpleCTDataset


class Trainer:
    """Training manager for LUMEN models"""
    
    def __init__(
        self,
        model_name='lungmaxvit',
        num_classes=3,
        learning_rate=1e-4,
        weight_decay=1e-5,
        num_epochs=50,
        device=None,
        checkpoint_dir='checkpoints',
        use_amp=True
    ):
        self.model_name = model_name
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.num_epochs = num_epochs
        self.device = device if device else get_device()
        self.checkpoint_dir = Path(checkpoint_dir) / model_name
        self.use_amp = use_amp and torch.cuda.is_available()
        
        # Create checkpoint directory
        ensure_dir(self.checkpoint_dir)
        
        # Initialize model
        self.model = create_model(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=True,
            dropout=0.3
        ).to(self.device)
        
        # Loss function (BCEWithLogitsLoss for multi-label)
        self.criterion = nn.BCEWithLogitsLoss()
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=num_epochs,
            eta_min=1e-6
        )
        
        # Mixed precision scaler
        self.scaler = GradScaler() if self.use_amp else None
        
        # Metrics tracking
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        
        print(f"\n{'='*60}")
        print(f"Trainer initialized for {model_name}")
        print(f"Device: {self.device}")
        print(f"Mixed Precision: {self.use_amp}")
        print(f"Learning Rate: {learning_rate}")
        print(f"Weight Decay: {weight_decay}")
        print(f"Num Epochs: {num_epochs}")
        print(f"Checkpoint Dir: {self.checkpoint_dir}")
        print(f"{'='*60}\n")
    
    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        
        losses = AverageMeter()
        
        pbar = tqdm(train_loader, desc='Training')
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.use_amp:
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                # Backward pass with scaling
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
            
            # Update metrics
            losses.update(loss.item(), images.size(0))
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{losses.avg:.4f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.6f}'
            })
        
        return losses.avg
    
    def validate(self, val_loader):
        """Validate model"""
        self.model.eval()
        
        losses = AverageMeter()
        all_outputs = []
        all_labels = []
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc='Validation')
            
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                if self.use_amp:
                    with autocast():
                        outputs = self.model(images)
                        loss = self.criterion(outputs, labels)
                else:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                # Update metrics
                losses.update(loss.item(), images.size(0))
                
                # Store predictions
                all_outputs.append(torch.sigmoid(outputs).cpu())
                all_labels.append(labels.cpu())
                
                # Update progress bar
                pbar.set_postfix({'loss': f'{losses.avg:.4f}'})
        
        # Concatenate all predictions
        all_outputs = torch.cat(all_outputs, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        
        return losses.avg, all_outputs, all_labels
    
    def train(self, train_loader, val_loader):
        """Full training loop"""
        print(f"\nStarting training for {self.num_epochs} epochs...")
        print(f"Train batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}\n")
        
        start_time = time.time()
        
        for epoch in range(1, self.num_epochs + 1):
            print(f"\nEpoch {epoch}/{self.num_epochs}")
            print('-' * 60)
            
            # Train
            train_loss = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss, val_outputs, val_labels = self.validate(val_loader)
            self.val_losses.append(val_loss)
            
            # Update scheduler
            self.scheduler.step()
            
            # Calculate metrics
            val_preds = (val_outputs > 0.5).float()
            accuracy = (val_preds == val_labels).float().mean().item()
            
            # Print epoch summary
            print(f"\nEpoch {epoch} Summary:")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_loss:.4f}")
            print(f"  Val Accuracy: {accuracy:.4f}")
            print(f"  Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Save checkpoint
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'best_val_loss': self.best_val_loss,
                'best_epoch': self.best_epoch,
            }
            
            # Save last checkpoint
            save_checkpoint(
                checkpoint,
                self.checkpoint_dir / 'last_checkpoint.pth'
            )
            
            # Save best checkpoint
            if is_best:
                save_checkpoint(
                    checkpoint,
                    self.checkpoint_dir / 'best_checkpoint.pth'
                )
                print(f"  *** New best model saved! ***")
        
        # Training complete
        elapsed_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"Training completed in {elapsed_time/60:.2f} minutes")
        print(f"Best validation loss: {self.best_val_loss:.4f} (epoch {self.best_epoch})")
        print(f"{'='*60}\n")
        
        return self.model


def train_all_models(
    train_loader,
    val_loader,
    num_epochs=30,
    learning_rate=1e-4,
    checkpoint_dir='checkpoints'
):
    """Train all three models (LungMaxViT, EfficientNet, DenseNet)"""
    
    model_names = ['lungmaxvit', 'efficientnet', 'densenet']
    trained_models = {}
    
    for model_name in model_names:
        print(f"\n{'#'*70}")
        print(f"# Training {model_name.upper()}")
        print(f"{'#'*70}\n")
        
        trainer = Trainer(
            model_name=model_name,
            num_classes=3,
            learning_rate=learning_rate,
            num_epochs=num_epochs,
            checkpoint_dir=checkpoint_dir,
            use_amp=True
        )
        
        model = trainer.train(train_loader, val_loader)
        trained_models[model_name] = model
    
    return trained_models


def create_dummy_dataloaders(num_train=200, num_val=50, batch_size=16):
    """Create dummy dataloaders for testing"""
    
    # Generate random data
    train_images = np.random.randn(num_train, 3, 224, 224).astype(np.float32)
    train_labels = np.random.randint(0, 2, (num_train, 3)).astype(np.float32)
    
    val_images = np.random.randn(num_val, 3, 224, 224).astype(np.float32)
    val_labels = np.random.randint(0, 2, (num_val, 3)).astype(np.float32)
    
    # Create datasets
    train_dataset = SimpleCTDataset(train_images, train_labels)
    val_dataset = SimpleCTDataset(val_images, val_labels)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    return train_loader, val_loader


def main():
    """Main training script"""
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Create dummy dataloaders
    print("Creating dummy dataloaders...")
    train_loader, val_loader = create_dummy_dataloaders(
        num_train=200,
        num_val=50,
        batch_size=16
    )
    
    # Train single model (LungMaxViT)
    print("\nTraining LungMaxViT...")
    trainer = Trainer(
        model_name='lungmaxvit',
        num_classes=3,
        learning_rate=1e-4,
        num_epochs=5,
        checkpoint_dir='checkpoints',
        use_amp=True
    )
    
    model = trainer.train(train_loader, val_loader)
    
    print("\nTraining complete!")


if __name__ == '__main__':
    main()
