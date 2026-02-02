"""
Video dataset loader for V-JEPA training
"""

import torch
from torch.utils.data import Dataset
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import random


class VideoDataset(Dataset):
    """
    Dataset for loading videos for V-JEPA training
    
    Supports various video formats and provides temporal sampling
    """
    
    def __init__(
        self,
        data_path: str,
        num_frames: int = 16,
        img_size: int = 224,
        sampling_rate: int = 2,
        mode: str = 'train',
        augmentation: bool = True
    ):
        """
        Args:
            data_path: Path to video directory or file list
            num_frames: Number of frames to sample
            img_size: Size to resize frames to
            sampling_rate: Temporal sampling rate (sample every N frames)
            mode: 'train' or 'val'
            augmentation: Whether to apply augmentation
        """
        self.data_path = Path(data_path)
        self.num_frames = num_frames
        self.img_size = img_size
        self.sampling_rate = sampling_rate
        self.mode = mode
        self.augmentation = augmentation and mode == 'train'
        
        # Load video paths
        self.video_paths = self._load_video_paths()
        
        print(f"Loaded {len(self.video_paths)} videos from {data_path}")
    
    def _load_video_paths(self) -> List[Path]:
        """Load all video file paths"""
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
        
        if self.data_path.is_file():
            # Load from file list
            with open(self.data_path) as f:
                paths = [Path(line.strip()) for line in f]
        else:
            # Load from directory
            paths = []
            for ext in video_extensions:
                paths.extend(self.data_path.rglob(f'*{ext}'))
        
        return sorted(paths)
    
    def __len__(self) -> int:
        return len(self.video_paths)
    
    def _load_video(self, video_path: Path) -> np.ndarray:
        """Load video and extract frames"""
        cap = cv2.VideoCapture(str(video_path))
        
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        
        cap.release()
        
        if len(frames) == 0:
            raise ValueError(f"Could not load video: {video_path}")
        
        return np.array(frames)
    
    def _temporal_sampling(self, frames: np.ndarray) -> np.ndarray:
        """Sample frames temporally"""
        total_frames = len(frames)
        required_frames = self.num_frames * self.sampling_rate
        
        if total_frames < required_frames:
            # Repeat frames if video is too short
            frames = np.tile(frames, (required_frames // total_frames + 1, 1, 1, 1))
            total_frames = len(frames)
        
        # Random start position for training
        if self.mode == 'train':
            start_idx = random.randint(0, max(0, total_frames - required_frames))
        else:
            # Center crop for validation
            start_idx = (total_frames - required_frames) // 2
        
        # Sample frames
        indices = np.arange(start_idx, start_idx + required_frames, self.sampling_rate)
        sampled_frames = frames[indices[:self.num_frames]]
        
        return sampled_frames
    
    def _spatial_transform(self, frames: np.ndarray) -> np.ndarray:
        """Resize and crop frames"""
        H, W = frames.shape[1:3]
        
        # Resize shorter side to img_size
        if H < W:
            new_h, new_w = self.img_size, int(W * self.img_size / H)
        else:
            new_h, new_w = int(H * self.img_size / W), self.img_size
        
        resized_frames = []
        for frame in frames:
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            resized_frames.append(resized)
        
        frames = np.array(resized_frames)
        
        # Random crop for training, center crop for validation
        if self.mode == 'train' and self.augmentation:
            # Random crop
            h_start = random.randint(0, max(0, new_h - self.img_size))
            w_start = random.randint(0, max(0, new_w - self.img_size))
        else:
            # Center crop
            h_start = (new_h - self.img_size) // 2
            w_start = (new_w - self.img_size) // 2
        
        frames = frames[:, h_start:h_start+self.img_size, w_start:w_start+self.img_size]
        
        return frames
    
    def _augmentation(self, frames: np.ndarray) -> np.ndarray:
        """Apply data augmentation"""
        if not self.augmentation:
            return frames
        
        # Random horizontal flip
        if random.random() > 0.5:
            frames = np.flip(frames, axis=2).copy()
        
        # Color jitter (simple version)
        if random.random() > 0.5:
            brightness_factor = 0.8 + random.random() * 0.4  # [0.8, 1.2]
            frames = np.clip(frames * brightness_factor, 0, 255).astype(np.uint8)
        
        return frames
    
    def _normalize(self, frames: np.ndarray) -> torch.Tensor:
        """Normalize frames to [-1, 1]"""
        # Convert to float and normalize to [0, 1]
        frames = frames.astype(np.float32) / 255.0
        
        # Normalize using ImageNet stats
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        
        frames = (frames - mean) / std
        
        # Convert to tensor [T, H, W, C] -> [T, C, H, W]
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2)
        
        return frames
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        """
        Get video clip
        
        Returns:
            video: Tensor of shape [T, C, H, W]
        """
        video_path = self.video_paths[idx]
        
        try:
            # Load video
            frames = self._load_video(video_path)
            
            # Temporal sampling
            frames = self._temporal_sampling(frames)
            
            # Spatial transform
            frames = self._spatial_transform(frames)
            
            # Augmentation
            frames = self._augmentation(frames)
            
            # Normalize
            frames = self._normalize(frames)
            
            return frames
            
        except Exception as e:
            print(f"Error loading video {video_path}: {e}")
            # Return random video on error
            return self.__getitem__(random.randint(0, len(self) - 1))


class DummyVideoDataset(Dataset):
    """
    Dummy dataset for testing
    Generates random video clips
    """
    
    def __init__(
        self,
        num_videos: int = 1000,
        num_frames: int = 16,
        img_size: int = 224
    ):
        self.num_videos = num_videos
        self.num_frames = num_frames
        self.img_size = img_size
    
    def __len__(self) -> int:
        return self.num_videos
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        """Generate random video clip"""
        # Random video clip [T, C, H, W]
        video = torch.randn(self.num_frames, 3, self.img_size, self.img_size)
        return video


def video_collate_fn(batch: List[torch.Tensor]) -> torch.Tensor:
    """
    Collate function for video batches
    
    Args:
        batch: List of video tensors [T, C, H, W]
    
    Returns:
        Batched tensor [B, T, C, H, W]
    """
    return torch.stack(batch, dim=0)


if __name__ == "__main__":
    # Test dataset
    print("Testing VideoDataset...")
    
    # Create dummy dataset
    dataset = DummyVideoDataset(num_videos=100, num_frames=16, img_size=224)
    
    print(f"Dataset size: {len(dataset)}")
    
    # Test loading
    video = dataset[0]
    print(f"Video shape: {video.shape}")
    print(f"Video dtype: {video.dtype}")
    print(f"Video range: [{video.min():.2f}, {video.max():.2f}]")
    
    # Test dataloader
    from torch.utils.data import DataLoader
    
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
        collate_fn=video_collate_fn
    )
    
    batch = next(iter(loader))
    print(f"\nBatch shape: {batch.shape}")
    
    print("\nDataset test passed!")
