# V-JEPA: Video Joint-Embedding Predictive Architecture

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A PyTorch implementation of V-JEPA (Video Joint-Embedding Predictive Architecture), Meta AI's self-supervised learning approach for video understanding.

![V-JEPA Architecture](docs/architecture.png)

## 🌟 Overview

V-JEPA learns video representations by predicting masked spatiotemporal regions in an abstract embedding space, without requiring any labeled data. This approach enables the model to learn rich, transferable representations of video dynamics.

### Key Features

- ✅ **Self-Supervised Learning**: No labels required
- ✅ **Spatiotemporal Masking**: Learns from video context
- ✅ **Efficient Training**: Predicts in latent space, not pixels
- ✅ **Scalable**: Works with large video datasets
- ✅ **Transfer Learning**: Pre-trained models for downstream tasks

## 🏗️ Architecture

V-JEPA consists of three main components:

1. **Context Encoder**: Vision Transformer that processes visible video patches
2. **Predictor Network**: Lightweight transformer that predicts target embeddings
3. **Target Encoder**: Momentum-updated encoder (EMA) for stable representations

```
Video Input → Masking → Context Encoder → Predictor → Loss ← Target Encoder
                                                              ↑
                                                    (momentum update, no grad)
```

## 📦 Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.8+ (for GPU training)

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/vjepa-implementation.git
cd vjepa-implementation

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install the package in development mode
pip install -e .
```

## 🚀 Quick Start

### Training

```python
from vjepa import VJEPA, VJEPAConfig, VideoDataset
import torch

# Configuration
config = VJEPAConfig(
    img_size=224,
    patch_size=16,
    num_frames=16,
    embed_dim=768,
    depth=12,
    num_heads=12,
    mask_ratio=0.7
)

# Initialize model
model = VJEPA(config)

# Load your video dataset
dataset = VideoDataset('path/to/videos', num_frames=16)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=32)

# Train
trainer = VJEPATrainer(model, dataloader)
trainer.train(epochs=100)
```

### Inference / Feature Extraction

```python
from vjepa import VJEPA
import torch

# Load pre-trained model
model = VJEPA.from_pretrained('vjepa-base-kinetics400')

# Extract features from video
video = torch.randn(1, 16, 3, 224, 224)  # [B, T, C, H, W]
features = model.encode(video)

print(f"Video features shape: {features.shape}")
# Output: torch.Size([1, 768])
```

## 📊 Training

### Single GPU

```bash
python train.py \
    --data_path /path/to/videos \
    --output_dir ./checkpoints \
    --batch_size 32 \
    --epochs 100 \
    --lr 1.5e-4
```

### Multi-GPU (Distributed)

```bash
torchrun --nproc_per_node=4 train.py \
    --data_path /path/to/videos \
    --output_dir ./checkpoints \
    --batch_size 128 \
    --epochs 100 \
    --distributed
```

### Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--img_size` | 224 | Input frame size |
| `--patch_size` | 16 | Patch size for ViT |
| `--num_frames` | 16 | Number of frames per clip |
| `--mask_ratio` | 0.7 | Ratio of patches to mask |
| `--embed_dim` | 768 | Embedding dimension |
| `--depth` | 12 | Number of transformer blocks |
| `--momentum` | 0.996 | EMA momentum for target encoder |
| `--lr` | 1.5e-4 | Learning rate |
| `--warmup_epochs` | 10 | Warmup epochs |

## 🎯 Pre-trained Models

We provide pre-trained models on various datasets:

| Model | Dataset | Frames | Download |
|-------|---------|--------|----------|
| V-JEPA Base | Kinetics-400 | 16 | [checkpoint](https://huggingface.co/...) |
| V-JEPA Large | Kinetics-700 | 16 | [checkpoint](https://huggingface.co/...) |
| V-JEPA Huge | Internal | 32 | [checkpoint](https://huggingface.co/...) |

### Loading Pre-trained Models

```python
from vjepa import VJEPA

# Load from HuggingFace
model = VJEPA.from_pretrained('vjepa-base-kinetics400')

# Or load local checkpoint
model = VJEPA.load_checkpoint('path/to/checkpoint.pth')
```

## 🔧 Fine-tuning on Downstream Tasks

### Action Recognition

```python
from vjepa import VJEPA, ActionClassifier

# Load pre-trained encoder
encoder = VJEPA.from_pretrained('vjepa-base-kinetics400')

# Add classification head
classifier = ActionClassifier(encoder, num_classes=101)

# Fine-tune on UCF-101
trainer = FineTuneTrainer(classifier, ucf101_dataloader)
trainer.train(epochs=50, freeze_encoder=False)
```

### Video Retrieval

```python
from vjepa import VJEPA
import torch

model = VJEPA.from_pretrained('vjepa-base-kinetics400')

# Extract features for database
database_features = []
for video in database_videos:
    features = model.encode(video)
    database_features.append(features)

# Query
query_features = model.encode(query_video)
similarity = torch.cosine_similarity(query_features, database_features)
```

## 📈 Evaluation

Evaluate on standard benchmarks:

```bash
# Action recognition on UCF-101
python evaluate.py \
    --task action_recognition \
    --dataset ucf101 \
    --checkpoint vjepa-base-kinetics400 \
    --split test

# Video retrieval on MSR-VTT
python evaluate.py \
    --task retrieval \
    --dataset msrvtt \
    --checkpoint vjepa-base-kinetics400
```

## 🛠️ Project Structure

```
vjepa-implementation/
├── vjepa/
│   ├── __init__.py
│   ├── model.py              # V-JEPA model implementation
│   ├── encoder.py            # Vision Transformer encoder
│   ├── predictor.py          # Predictor network
│   ├── masking.py            # Spatiotemporal masking strategies
│   ├── config.py             # Model configurations
│   └── utils.py              # Utility functions
├── data/
│   ├── dataset.py            # Video dataset loaders
│   ├── transforms.py         # Video augmentations
│   └── samplers.py           # Sampling strategies
├── training/
│   ├── trainer.py            # Training loop
│   ├── loss.py               # Loss functions
│   └── optimizer.py          # Optimizers and schedulers
├── evaluation/
│   ├── evaluate.py           # Evaluation scripts
│   └── metrics.py            # Evaluation metrics
├── scripts/
│   ├── train.py              # Training script
│   ├── finetune.py           # Fine-tuning script
│   └── extract_features.py  # Feature extraction
├── notebooks/
│   ├── demo.ipynb            # Interactive demo
│   └── visualization.ipynb   # Visualization tools
├── tests/
│   └── test_model.py         # Unit tests
├── requirements.txt
├── setup.py
└── README.md
```

## 🧪 Example Notebooks

- [**Demo Notebook**](notebooks/demo.ipynb): Interactive demo with visualization
- [**Training Tutorial**](notebooks/training_tutorial.ipynb): Step-by-step training guide
- [**Fine-tuning Guide**](notebooks/finetuning.ipynb): Transfer learning examples

## 📖 Documentation

Full documentation is available at [https://vjepa-docs.readthedocs.io](https://vjepa-docs.readthedocs.io)

### Key Concepts

- [Architecture Overview](docs/architecture.md)
- [Masking Strategies](docs/masking.md)
- [Training Best Practices](docs/training.md)
- [Fine-tuning Guide](docs/finetuning.md)
- [API Reference](docs/api.md)

## 🔬 Research

This implementation is based on the paper:

**"Revisiting Feature Prediction for Learning Visual Representations from Video"**  
*Adrien Bardes, Quentin Garrido, Jean Ponce, Xinlei Chen, Michael Rabbat, Yann LeCun, Mido Assran, Nicolas Ballas*  
Meta AI Research, 2024

```bibtex
@article{bardes2024vjepa,
  title={Revisiting Feature Prediction for Learning Visual Representations from Video},
  author={Bardes, Adrien and Garrido, Quentin and Ponce, Jean and Chen, Xinlei and Rabbat, Michael and LeCun, Yann and Assran, Mido and Ballas, Nicolas},
  journal={arXiv preprint arXiv:2404.xxxxx},
  year={2024}
}
```

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### Development Setup

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/

# Format code
black vjepa/
isort vjepa/

# Type checking
mypy vjepa/
```

## 📝 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Meta AI Research for the original V-JEPA research
- PyTorch team for the deep learning framework
- Vision Transformer implementation inspired by [timm](https://github.com/huggingface/pytorch-image-models)

## 📧 Contact

- **Issues**: [GitHub Issues](https://github.com/yourusername/vjepa-implementation/issues)
- **Discussions**: [GitHub Discussions](https://github.com/yourusername/vjepa-implementation/discussions)
- **Email**: your.email@example.com

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=yourusername/vjepa-implementation&type=Date)](https://star-history.com/#yourusername/vjepa-implementation&Date)

---

Made with ❤️ by [Your Name](https://github.com/yourusername)
