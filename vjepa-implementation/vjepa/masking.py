"""
Spatiotemporal masking strategies for V-JEPA
"""

import torch
import numpy as np
from typing import Tuple, List


class MaskingStrategy:
    """Base class for masking strategies"""
    
    def __init__(self, mask_ratio: float = 0.7):
        self.mask_ratio = mask_ratio
    
    def __call__(
        self,
        batch_size: int,
        num_patches: int,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate context and target masks
        
        Args:
            batch_size: Batch size
            num_patches: Total number of patches
            device: Device to create tensors on
        
        Returns:
            context_mask: Binary mask for context [B, N] (True = visible)
            target_mask: Binary mask for targets [B, N] (True = predict)
        """
        raise NotImplementedError


class RandomMasking(MaskingStrategy):
    """Random masking of patches"""
    
    def __call__(
        self,
        batch_size: int,
        num_patches: int,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        # Generate random masks for each sample in batch
        rand = torch.rand(batch_size, num_patches, device=device)
        
        # Context mask: keep patches with low random values
        context_mask = rand < (1 - self.mask_ratio)
        
        # Target mask: predict the masked patches
        target_mask = ~context_mask
        
        return context_mask, target_mask


class TubeMasking(MaskingStrategy):
    """
    Tube masking: mask contiguous temporal tubes
    Encourages learning temporal dynamics
    """
    
    def __init__(
        self,
        mask_ratio: float = 0.7,
        spatial_size: int = 14,  # sqrt of spatial patches (14x14 = 196)
        temporal_size: int = 8,   # number of temporal frames
        tube_width: int = 4,
        tube_height: int = 4,
        tube_length: int = 4
    ):
        super().__init__(mask_ratio)
        self.spatial_size = spatial_size
        self.temporal_size = temporal_size
        self.tube_width = tube_width
        self.tube_height = tube_height
        self.tube_length = tube_length
    
    def __call__(
        self,
        batch_size: int,
        num_patches: int,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        masks = []
        
        for _ in range(batch_size):
            # Initialize mask (all visible)
            mask = torch.ones(
                self.temporal_size,
                self.spatial_size,
                self.spatial_size,
                device=device,
                dtype=torch.bool
            )
            
            # Calculate number of tubes to mask
            total_patches = num_patches
            target_masked = int(total_patches * self.mask_ratio)
            
            masked_count = 0
            attempts = 0
            max_attempts = 100
            
            while masked_count < target_masked and attempts < max_attempts:
                # Random starting position
                t = np.random.randint(0, max(1, self.temporal_size - self.tube_length + 1))
                h = np.random.randint(0, max(1, self.spatial_size - self.tube_height + 1))
                w = np.random.randint(0, max(1, self.spatial_size - self.tube_width + 1))
                
                # Mask tube
                t_end = min(t + self.tube_length, self.temporal_size)
                h_end = min(h + self.tube_height, self.spatial_size)
                w_end = min(w + self.tube_width, self.spatial_size)
                
                tube_volume = (t_end - t) * (h_end - h) * (w_end - w)
                
                if masked_count + tube_volume <= target_masked * 1.1:  # Allow 10% tolerance
                    mask[t:t_end, h:h_end, w:w_end] = False
                    masked_count += tube_volume
                
                attempts += 1
            
            # Flatten mask
            mask = mask.flatten()
            masks.append(mask)
        
        # Stack masks
        context_mask = torch.stack(masks)
        target_mask = ~context_mask
        
        return context_mask, target_mask


class BlockMasking(MaskingStrategy):
    """
    Block masking: mask spatial blocks across time
    Encourages learning spatial relationships
    """
    
    def __init__(
        self,
        mask_ratio: float = 0.7,
        spatial_size: int = 14,
        temporal_size: int = 8,
        block_size: int = 4,
        num_blocks: int = 8
    ):
        super().__init__(mask_ratio)
        self.spatial_size = spatial_size
        self.temporal_size = temporal_size
        self.block_size = block_size
        self.num_blocks = num_blocks
    
    def __call__(
        self,
        batch_size: int,
        num_patches: int,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        masks = []
        
        for _ in range(batch_size):
            # Initialize mask (all visible)
            mask = torch.ones(
                self.temporal_size,
                self.spatial_size,
                self.spatial_size,
                device=device,
                dtype=torch.bool
            )
            
            # Mask blocks at random positions
            for _ in range(self.num_blocks):
                # Random position
                h = np.random.randint(0, max(1, self.spatial_size - self.block_size + 1))
                w = np.random.randint(0, max(1, self.spatial_size - self.block_size + 1))
                
                # Mask across all time steps
                h_end = min(h + self.block_size, self.spatial_size)
                w_end = min(w + self.block_size, self.spatial_size)
                
                mask[:, h:h_end, w:w_end] = False
            
            # Flatten mask
            mask = mask.flatten()
            masks.append(mask)
        
        # Stack masks
        context_mask = torch.stack(masks)
        target_mask = ~context_mask
        
        return context_mask, target_mask


class FrameMasking(MaskingStrategy):
    """
    Frame masking: mask entire frames
    Encourages learning to predict future frames
    """
    
    def __init__(
        self,
        mask_ratio: float = 0.5,
        spatial_size: int = 14,
        temporal_size: int = 8,
        consecutive: bool = True
    ):
        super().__init__(mask_ratio)
        self.spatial_size = spatial_size
        self.temporal_size = temporal_size
        self.consecutive = consecutive
    
    def __call__(
        self,
        batch_size: int,
        num_patches: int,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        masks = []
        num_frames_to_mask = int(self.temporal_size * self.mask_ratio)
        
        for _ in range(batch_size):
            # Initialize mask (all visible)
            mask = torch.ones(
                self.temporal_size,
                self.spatial_size,
                self.spatial_size,
                device=device,
                dtype=torch.bool
            )
            
            if self.consecutive:
                # Mask consecutive frames (e.g., predict future)
                start_frame = np.random.randint(0, self.temporal_size - num_frames_to_mask + 1)
                mask[start_frame:start_frame + num_frames_to_mask] = False
            else:
                # Mask random frames
                frames_to_mask = np.random.choice(
                    self.temporal_size,
                    num_frames_to_mask,
                    replace=False
                )
                mask[frames_to_mask] = False
            
            # Flatten mask
            mask = mask.flatten()
            masks.append(mask)
        
        # Stack masks
        context_mask = torch.stack(masks)
        target_mask = ~context_mask
        
        return context_mask, target_mask


class AdaptiveMasking(MaskingStrategy):
    """
    Adaptive masking: combine multiple strategies
    Randomly selects from different masking approaches
    """
    
    def __init__(
        self,
        mask_ratio: float = 0.7,
        spatial_size: int = 14,
        temporal_size: int = 8,
        strategies: List[str] = ['random', 'tube', 'block', 'frame']
    ):
        super().__init__(mask_ratio)
        
        # Initialize all strategies
        self.strategies_dict = {
            'random': RandomMasking(mask_ratio),
            'tube': TubeMasking(mask_ratio, spatial_size, temporal_size),
            'block': BlockMasking(mask_ratio, spatial_size, temporal_size),
            'frame': FrameMasking(mask_ratio, spatial_size, temporal_size)
        }
        
        # Filter to only requested strategies
        self.strategies = [self.strategies_dict[s] for s in strategies if s in self.strategies_dict]
        
        if not self.strategies:
            raise ValueError(f"No valid strategies provided. Available: {list(self.strategies_dict.keys())}")
    
    def __call__(
        self,
        batch_size: int,
        num_patches: int,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        # Randomly select a strategy
        strategy = np.random.choice(self.strategies)
        
        return strategy(batch_size, num_patches, device)


def get_masking_strategy(
    strategy_name: str,
    mask_ratio: float = 0.7,
    **kwargs
) -> MaskingStrategy:
    """
    Factory function to get masking strategy
    
    Args:
        strategy_name: Name of strategy ('random', 'tube', 'block', 'frame', 'adaptive')
        mask_ratio: Ratio of patches to mask
        **kwargs: Additional arguments for specific strategies
    
    Returns:
        MaskingStrategy instance
    """
    strategies = {
        'random': RandomMasking,
        'tube': TubeMasking,
        'block': BlockMasking,
        'frame': FrameMasking,
        'adaptive': AdaptiveMasking
    }
    
    if strategy_name not in strategies:
        raise ValueError(f"Unknown strategy: {strategy_name}. Available: {list(strategies.keys())}")
    
    return strategies[strategy_name](mask_ratio=mask_ratio, **kwargs)


if __name__ == "__main__":
    # Test masking strategies
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    batch_size = 4
    spatial_size = 14
    temporal_size = 8
    num_patches = spatial_size * spatial_size * temporal_size
    
    print("Testing masking strategies...")
    print(f"Total patches: {num_patches}\n")
    
    strategies = {
        'Random': RandomMasking(0.7),
        'Tube': TubeMasking(0.7, spatial_size, temporal_size),
        'Block': BlockMasking(0.7, spatial_size, temporal_size),
        'Frame': FrameMasking(0.5, spatial_size, temporal_size),
        'Adaptive': AdaptiveMasking(0.7, spatial_size, temporal_size)
    }
    
    for name, strategy in strategies.items():
        context_mask, target_mask = strategy(batch_size, num_patches, device)
        
        context_ratio = context_mask.float().mean().item()
        target_ratio = target_mask.float().mean().item()
        
        print(f"{name} Masking:")
        print(f"  Context ratio: {context_ratio:.2%}")
        print(f"  Target ratio: {target_ratio:.2%}")
        print(f"  Shape: {context_mask.shape}\n")
