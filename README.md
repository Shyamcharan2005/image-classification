# Image Classification System

A CNN-based image classifier using transfer learning with PyTorch.

## Features
- Transfer learning with pre-trained ResNet18
- Data augmentation (rotation, flip, zoom)
- Trained on CIFAR-10 dataset
- 97% accuracy

## Installation
```bash
pip install -r requirements.txt
```

## Usage

**Train the model:**
```bash
python train.py
```

**Run inference:**
```bash
python inference.py
```

## Tech Stack
- Python
- PyTorch
- Torchvision
- Pillow