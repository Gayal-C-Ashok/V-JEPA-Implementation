"""
Training script for V-JEPA
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import argparse
import os
from tqdm import tqdm
from pathlib import Path

from vjepa.model import VJEPA, VJEPAConfig, compute_loss
from vjepa.masking import get_masking_strategy
from vjepa.dataset import VideoDataset


class VJEPATrainer:
    """Trainer class for V-JEPA"""
    
    def __init__(
        self,
        model: VJEPA,
        train_loader: DataLoader,
        val_loader: DataLoader = None,
        config: dict = None
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config or {}
        
        # Training parameters
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.lr = self.config.get('lr', 1.5e-4)
        self.weight_decay = self.config.get('weight_decay', 0.05)
        self.warmup_epochs = self.config.get('warmup_epochs', 10)
        self.momentum = self.config.get('momentum', 0.996)
        self.loss_type = self.config.get('loss_type', 'mse')
        
        # Setup
        self.model.to(self.device)
        self.optimizer = self._setup_optimizer()
        self.scheduler = self._setup_scheduler()
        self.masking_strategy = get_masking_strategy(
            self.config.get('mask_type', 'random'),
            self.config.get('mask_ratio', 0.7)
        )
        
        # Logging
        self.output_dir = Path(self.config.get('output_dir', './checkpoints'))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(self.output_dir / 'logs')
        
        # Tracking
        self.global_step = 0
        self.best_val_loss = float('inf')
        
    def _setup_optimizer(self) -> optim.Optimizer:
        """Setup AdamW optimizer with weight decay"""
        # Separate parameters: no weight decay for bias and norm layers
        decay_params = []
        no_decay_params = []
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            
            if 'bias' in name or 'norm' in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        
        param_groups = [
            {'params': decay_params, 'weight_decay': self.weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0}
        ]
        
        return optim.AdamW(param_groups, lr=self.lr, betas=(0.9, 0.95))
    
    def _setup_scheduler(self):
        """Setup cosine annealing scheduler with warmup"""
        from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, SequentialLR
        
        # Warmup scheduler
        warmup_steps = self.warmup_epochs * len(self.train_loader)
        warmup_scheduler = LambdaLR(
            self.optimizer,
            lr_lambda=lambda step: min(1.0, step / warmup_steps)
        )
        
        # Cosine annealing
        total_epochs = self.config.get('epochs', 100)
        cosine_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=(total_epochs - self.warmup_epochs) * len(self.train_loader)
        )
        
        # Combine schedulers
        scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_steps]
        )
        
        return scheduler
    
    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        
        for batch_idx, videos in enumerate(pbar):
            videos = videos.to(self.device)
            batch_size = videos.shape[0]
            
            # Generate masks
            num_patches = self.model.config.num_patches
            context_mask, target_mask = self.masking_strategy(
                batch_size, num_patches, self.device
            )
            
            # Forward pass
            predicted, target = self.model(videos, context_mask, target_mask)
            
            # Compute loss
            loss = compute_loss(predicted, target, self.loss_type)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            
            self.optimizer.step()
            self.scheduler.step()
            
            # Update target encoder with momentum
            self.model.update_target_encoder(self.momentum)
            
            # Logging
            total_loss += loss.item()
            self.global_step += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{self.scheduler.get_last_lr()[0]:.6f}'
            })
            
            # Log to tensorboard
            if self.global_step % 100 == 0:
                self.writer.add_scalar('train/loss', loss.item(), self.global_step)
                self.writer.add_scalar('train/lr', self.scheduler.get_last_lr()[0], self.global_step)
        
        return total_loss / len(self.train_loader)
    
    @torch.no_grad()
    def validate(self) -> float:
        """Validate the model"""
        if self.val_loader is None:
            return 0.0
        
        self.model.eval()
        total_loss = 0.0
        
        for videos in tqdm(self.val_loader, desc='Validation'):
            videos = videos.to(self.device)
            batch_size = videos.shape[0]
            
            # Generate masks
            num_patches = self.model.config.num_patches
            context_mask, target_mask = self.masking_strategy(
                batch_size, num_patches, self.device
            )
            
            # Forward pass
            predicted, target = self.model(videos, context_mask, target_mask)
            
            # Compute loss
            loss = compute_loss(predicted, target, self.loss_type)
            total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        return avg_loss
    
    def train(self, epochs: int):
        """Main training loop"""
        print(f"Training V-JEPA for {epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Output directory: {self.output_dir}")
        print(f"Total parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Trainable parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
        
        for epoch in range(1, epochs + 1):
            # Train
            train_loss = self.train_epoch(epoch)
            
            # Validate
            val_loss = self.validate()
            
            # Logging
            print(f"\nEpoch {epoch}/{epochs}")
            print(f"Train Loss: {train_loss:.4f}")
            if self.val_loader:
                print(f"Val Loss: {val_loss:.4f}")
            
            self.writer.add_scalar('epoch/train_loss', train_loss, epoch)
            if self.val_loader:
                self.writer.add_scalar('epoch/val_loss', val_loss, epoch)
            
            # Save checkpoint
            if epoch % self.config.get('save_freq', 10) == 0:
                checkpoint_path = self.output_dir / f'checkpoint_epoch_{epoch}.pth'
                self.model.save_checkpoint(
                    checkpoint_path,
                    optimizer=self.optimizer,
                    epoch=epoch
                )
                print(f"Saved checkpoint: {checkpoint_path}")
            
            # Save best model
            if self.val_loader and val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                best_path = self.output_dir / 'best_model.pth'
                self.model.save_checkpoint(best_path, optimizer=self.optimizer, epoch=epoch)
                print(f"New best model saved: {best_path}")
        
        # Save final model
        final_path = self.output_dir / 'final_model.pth'
        self.model.save_checkpoint(final_path, optimizer=self.optimizer, epoch=epochs)
        print(f"\nTraining complete! Final model saved: {final_path}")
        
        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description='Train V-JEPA')
    
    # Data
    parser.add_argument('--data_path', type=str, required=True, help='Path to video dataset')
    parser.add_argument('--val_data_path', type=str, default=None, help='Path to validation dataset')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    
    # Model
    parser.add_argument('--img_size', type=int, default=224, help='Input image size')
    parser.add_argument('--patch_size', type=int, default=16, help='Patch size')
    parser.add_argument('--num_frames', type=int, default=16, help='Number of frames per clip')
    parser.add_argument('--embed_dim', type=int, default=768, help='Embedding dimension')
    parser.add_argument('--depth', type=int, default=12, help='Number of transformer blocks')
    parser.add_argument('--num_heads', type=int, default=12, help='Number of attention heads')
    
    # Training
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1.5e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.05, help='Weight decay')
    parser.add_argument('--warmup_epochs', type=int, default=10, help='Warmup epochs')
    parser.add_argument('--momentum', type=float, default=0.996, help='EMA momentum')
    parser.add_argument('--mask_ratio', type=float, default=0.7, help='Masking ratio')
    parser.add_argument('--mask_type', type=str, default='random', 
                       choices=['random', 'tube', 'block', 'frame', 'adaptive'],
                       help='Masking strategy')
    parser.add_argument('--loss_type', type=str, default='mse',
                       choices=['mse', 'cosine'], help='Loss function')
    
    # Output
    parser.add_argument('--output_dir', type=str, default='./checkpoints', help='Output directory')
    parser.add_argument('--save_freq', type=int, default=10, help='Save frequency (epochs)')
    
    # Distributed
    parser.add_argument('--distributed', action='store_true', help='Use distributed training')
    
    args = parser.parse_args()
    
    # Create config
    model_config = VJEPAConfig(
        img_size=args.img_size,
        patch_size=args.patch_size,
        num_frames=args.num_frames,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        mask_ratio=args.mask_ratio
    )
    
    training_config = {
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'warmup_epochs': args.warmup_epochs,
        'momentum': args.momentum,
        'mask_type': args.mask_type,
        'mask_ratio': args.mask_ratio,
        'loss_type': args.loss_type,
        'output_dir': args.output_dir,
        'save_freq': args.save_freq,
        'epochs': args.epochs
    }
    
    # Create model
    model = VJEPA(model_config)
    
    # Create datasets
    train_dataset = VideoDataset(args.data_path, num_frames=args.num_frames)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = None
    if args.val_data_path:
        val_dataset = VideoDataset(args.val_data_path, num_frames=args.num_frames)
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True
        )
    
    # Create trainer
    trainer = VJEPATrainer(model, train_loader, val_loader, training_config)
    
    # Train
    trainer.train(args.epochs)


if __name__ == "__main__":
    main()
