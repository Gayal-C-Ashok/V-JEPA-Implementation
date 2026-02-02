"""
Quick Start Example for V-JEPA
Demonstrates basic usage for training and inference
"""

import torch
from vjepa import VJEPA, VJEPAConfig, DummyVideoDataset
from torch.utils.data import DataLoader


def example_training():
    """Example: Training V-JEPA from scratch"""
    print("=" * 60)
    print("Example 1: Training V-JEPA")
    print("=" * 60)
    
    # 1. Create configuration
    config = VJEPAConfig(
        img_size=224,
        patch_size=16,
        num_frames=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mask_ratio=0.7
    )
    
    # 2. Initialize model
    model = VJEPA(config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print(f"Model initialized on {device}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 3. Create dummy dataset
    dataset = DummyVideoDataset(num_videos=100, num_frames=16, img_size=224)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    # 4. Training loop (simplified)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    print("\nStarting training...")
    model.train()
    
    for epoch in range(3):  # Just 3 epochs for demo
        total_loss = 0
        
        for batch_idx, videos in enumerate(dataloader):
            videos = videos.to(device)
            batch_size = videos.shape[0]
            
            # Generate random masks
            num_patches = config.num_patches
            context_mask = torch.rand(batch_size, num_patches, device=device) > 0.7
            target_mask = ~context_mask
            
            # Forward pass
            predicted, target = model(videos, context_mask, target_mask)
            
            # Compute loss
            loss = torch.nn.functional.mse_loss(predicted, target)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Update target encoder
            model.update_target_encoder(momentum=0.996)
            
            total_loss += loss.item()
            
            if batch_idx % 10 == 0:
                print(f"Epoch {epoch+1}, Batch {batch_idx}, Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} completed. Average Loss: {avg_loss:.4f}\n")
    
    print("Training completed!\n")
    
    return model


def example_inference(model):
    """Example: Using trained model for inference"""
    print("=" * 60)
    print("Example 2: Inference - Feature Extraction")
    print("=" * 60)
    
    device = next(model.parameters()).device
    model.eval()
    
    # Create sample video
    video = torch.randn(1, 16, 3, 224, 224).to(device)
    print(f"Input video shape: {video.shape}")
    
    # Extract features
    with torch.no_grad():
        features = model.encode(video)
    
    print(f"Extracted features shape: {features.shape}")
    print(f"Feature vector: {features[0, :10]}")  # Show first 10 dimensions
    
    print("\nFeature extraction completed!\n")
    
    return features


def example_save_load():
    """Example: Saving and loading models"""
    print("=" * 60)
    print("Example 3: Save and Load Model")
    print("=" * 60)
    
    # Create and save model
    config = VJEPAConfig(embed_dim=384, depth=6)  # Smaller model for demo
    model = VJEPA(config)
    
    checkpoint_path = 'vjepa_checkpoint.pth'
    model.save_checkpoint(checkpoint_path)
    print(f"Model saved to {checkpoint_path}")
    
    # Load model
    loaded_model = VJEPA.from_pretrained(checkpoint_path)
    print(f"Model loaded from {checkpoint_path}")
    
    # Verify
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loaded_model = loaded_model.to(device)
    
    video = torch.randn(1, 16, 3, 224, 224).to(device)
    with torch.no_grad():
        features = loaded_model.encode(video)
    
    print(f"Loaded model works! Features shape: {features.shape}\n")


def example_masking_strategies():
    """Example: Different masking strategies"""
    print("=" * 60)
    print("Example 4: Masking Strategies")
    print("=" * 60)
    
    from vjepa import get_masking_strategy
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 2
    num_patches = 14 * 14 * 8  # 196 spatial * 8 temporal
    
    strategies = ['random', 'tube', 'block', 'frame']
    
    for strategy_name in strategies:
        strategy = get_masking_strategy(strategy_name, mask_ratio=0.7)
        context_mask, target_mask = strategy(batch_size, num_patches, device)
        
        context_ratio = context_mask.float().mean().item()
        target_ratio = target_mask.float().mean().item()
        
        print(f"\n{strategy_name.upper()} Masking:")
        print(f"  Context ratio: {context_ratio:.2%}")
        print(f"  Target ratio: {target_ratio:.2%}")
    
    print("\n")


def main():
    """Run all examples"""
    print("\n" + "=" * 60)
    print("V-JEPA Quick Start Examples")
    print("=" * 60 + "\n")
    
    # Example 1: Training
    model = example_training()
    
    # Example 2: Inference
    example_inference(model)
    
    # Example 3: Save/Load
    example_save_load()
    
    # Example 4: Masking strategies
    example_masking_strategies()
    
    print("=" * 60)
    print("All examples completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
