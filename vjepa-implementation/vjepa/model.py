"""
V-JEPA: Video Joint-Embedding Predictive Architecture
Main model implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from dataclasses import dataclass


@dataclass
class VJEPAConfig:
    """Configuration for V-JEPA model"""
    
    # Video input
    img_size: int = 224
    patch_size: int = 16
    num_frames: int = 16
    in_channels: int = 3
    
    # Architecture
    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    
    # Predictor
    predictor_depth: int = 6
    predictor_embed_dim: int = 384
    
    # Training
    mask_ratio: float = 0.7
    momentum: float = 0.996
    
    # Masking strategy
    mask_type: str = 'random'  # 'random', 'tube', 'block'
    
    def __post_init__(self):
        self.num_patches = (self.img_size // self.patch_size) ** 2 * self.num_frames


class PatchEmbed3D(nn.Module):
    """3D Patch Embedding for video"""
    
    def __init__(self, config: VJEPAConfig):
        super().__init__()
        self.config = config
        self.patch_size = config.patch_size
        
        # 3D convolution for patch embedding
        self.proj = nn.Conv3d(
            config.in_channels,
            config.embed_dim,
            kernel_size=(2, config.patch_size, config.patch_size),
            stride=(2, config.patch_size, config.patch_size)
        )
        
        # Positional embedding
        num_patches = (config.img_size // config.patch_size) ** 2 * (config.num_frames // 2)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, config.embed_dim))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input video [B, T, C, H, W]
        Returns:
            Embedded patches [B, N, D]
        """
        B, T, C, H, W = x.shape
        
        # Rearrange to [B, C, T, H, W] for Conv3d
        x = x.transpose(1, 2)
        
        # Patch embedding
        x = self.proj(x)  # [B, D, T', H', W']
        
        # Flatten spatial and temporal dimensions
        x = x.flatten(2).transpose(1, 2)  # [B, N, D]
        
        # Add positional embedding
        x = x + self.pos_embed
        
        return x


class Attention(nn.Module):
    """Multi-head self attention"""
    
    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        
        # Generate Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        
        return x


class MLP(nn.Module):
    """MLP block with GELU activation"""
    
    def __init__(self, in_features: int, hidden_features: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer encoder block"""
    
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer(nn.Module):
    """Vision Transformer encoder"""
    
    def __init__(self, config: VJEPAConfig):
        super().__init__()
        self.config = config
        
        self.patch_embed = PatchEmbed3D(config)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(config.embed_dim, config.num_heads, config.mlp_ratio)
            for _ in range(config.depth)
        ])
        
        self.norm = nn.LayerNorm(config.embed_dim)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input video [B, T, C, H, W]
            mask: Optional mask [B, N] (True = keep, False = mask)
        Returns:
            Encoded features [B, N, D]
        """
        # Patch embedding
        x = self.patch_embed(x)
        
        # Apply mask if provided
        if mask is not None:
            x = x * mask.unsqueeze(-1)
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)
        return x


class Predictor(nn.Module):
    """Lightweight predictor network"""
    
    def __init__(self, config: VJEPAConfig):
        super().__init__()
        
        # Project to predictor dimension
        self.proj = nn.Linear(config.embed_dim, config.predictor_embed_dim)
        
        # Predictor blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                config.predictor_embed_dim,
                config.num_heads // 2,
                config.mlp_ratio
            )
            for _ in range(config.predictor_depth)
        ])
        
        # Project back to encoder dimension
        self.proj_out = nn.Linear(config.predictor_embed_dim, config.embed_dim)
        self.norm = nn.LayerNorm(config.embed_dim)
        
    def forward(self, x: torch.Tensor, mask_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Context features [B, N_ctx, D]
            mask_tokens: Learnable tokens for masked positions [1, N_mask, D_pred]
        Returns:
            Predicted features [B, N_mask, D]
        """
        B = x.shape[0]
        
        # Project context
        x = self.proj(x)
        
        # Expand mask tokens
        mask_tokens = mask_tokens.expand(B, -1, -1)
        
        # Concatenate context and mask tokens
        x = torch.cat([x, mask_tokens], dim=1)
        
        # Predictor blocks
        for block in self.blocks:
            x = block(x)
        
        # Project back and normalize
        x = self.proj_out(x)
        x = self.norm(x)
        
        return x


class VJEPA(nn.Module):
    """
    V-JEPA: Video Joint-Embedding Predictive Architecture
    
    This model learns video representations through self-supervised learning
    by predicting masked spatiotemporal regions in embedding space.
    """
    
    def __init__(self, config: VJEPAConfig):
        super().__init__()
        self.config = config
        
        # Context encoder (trainable)
        self.context_encoder = VisionTransformer(config)
        
        # Target encoder (momentum updated, no gradients)
        self.target_encoder = VisionTransformer(config)
        
        # Predictor network
        self.predictor = Predictor(config)
        
        # Learnable mask tokens
        self.mask_tokens = nn.Parameter(
            torch.zeros(1, config.num_patches, config.predictor_embed_dim)
        )
        
        # Initialize target encoder with context encoder weights
        self._init_target_encoder()
        
        # Freeze target encoder
        for param in self.target_encoder.parameters():
            param.requires_grad = False
    
    def _init_target_encoder(self):
        """Initialize target encoder with context encoder weights"""
        for param_c, param_t in zip(
            self.context_encoder.parameters(),
            self.target_encoder.parameters()
        ):
            param_t.data.copy_(param_c.data)
    
    @torch.no_grad()
    def update_target_encoder(self, momentum: float = 0.996):
        """Update target encoder using exponential moving average"""
        for param_c, param_t in zip(
            self.context_encoder.parameters(),
            self.target_encoder.parameters()
        ):
            param_t.data = momentum * param_t.data + (1 - momentum) * param_c.data
    
    def forward(
        self,
        video: torch.Tensor,
        context_mask: torch.Tensor,
        target_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for training
        
        Args:
            video: Input video [B, T, C, H, W]
            context_mask: Mask for context encoder [B, N] (True = visible)
            target_mask: Mask for target regions [B, N] (True = predict)
        
        Returns:
            predicted_features: Predicted embeddings [B, N_target, D]
            target_features: Target embeddings [B, N_target, D]
        """
        # Encode context (visible patches)
        context_features = self.context_encoder(video, context_mask)
        
        # Predict masked regions
        predicted_features = self.predictor(context_features, self.mask_tokens)
        
        # Encode target (no gradients)
        with torch.no_grad():
            target_features = self.target_encoder(video)
        
        # Select only the masked regions
        predicted_features = predicted_features[:, target_mask]
        target_features = target_features[:, target_mask]
        
        return predicted_features, target_features
    
    @torch.no_grad()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """
        Encode video to feature representation
        
        Args:
            video: Input video [B, T, C, H, W]
        
        Returns:
            features: Video features [B, D]
        """
        # Use context encoder for inference
        features = self.context_encoder(video)
        
        # Global average pooling
        features = features.mean(dim=1)
        
        return features
    
    @classmethod
    def from_pretrained(cls, checkpoint_path: str) -> 'VJEPA':
        """Load pre-trained model from checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        config = checkpoint['config']
        
        model = cls(config)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        return model
    
    def save_checkpoint(self, path: str, optimizer=None, epoch=None):
        """Save model checkpoint"""
        checkpoint = {
            'config': self.config,
            'model_state_dict': self.state_dict(),
        }
        
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        if epoch is not None:
            checkpoint['epoch'] = epoch
        
        torch.save(checkpoint, path)


def compute_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    loss_type: str = 'mse'
) -> torch.Tensor:
    """
    Compute prediction loss in embedding space
    
    Args:
        predicted: Predicted embeddings [B, N, D]
        target: Target embeddings [B, N, D]
        loss_type: Type of loss ('mse' or 'cosine')
    
    Returns:
        loss: Scalar loss value
    """
    if loss_type == 'mse':
        loss = F.mse_loss(predicted, target)
    elif loss_type == 'cosine':
        # Normalize features
        predicted = F.normalize(predicted, dim=-1)
        target = F.normalize(target, dim=-1)
        
        # Negative cosine similarity
        loss = -(predicted * target).sum(dim=-1).mean()
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
    
    return loss


if __name__ == "__main__":
    # Test the model
    config = VJEPAConfig()
    model = VJEPA(config)
    
    # Create dummy input
    batch_size = 2
    video = torch.randn(batch_size, 16, 3, 224, 224)
    
    # Create masks
    num_patches = config.num_patches
    context_mask = torch.rand(batch_size, num_patches) > 0.7
    target_mask = ~context_mask
    
    # Forward pass
    pred, target = model(video, context_mask, target_mask)
    
    print(f"Predicted features shape: {pred.shape}")
    print(f"Target features shape: {target.shape}")
    
    # Compute loss
    loss = compute_loss(pred, target)
    print(f"Loss: {loss.item():.4f}")
    
    # Test encoding
    features = model.encode(video)
    print(f"Encoded features shape: {features.shape}")
