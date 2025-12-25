# Enhancing Medical Anomaly Detection via
Text-Adapted Few-Shot Learning with
Visual-Language Models

This is an implementation of "Enhancing Medical Anomaly Detection via Text-Adapted Few-Shot Learning with Visual-Language Models" with PyTorch.



## Installation

### Requirements

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Device
Single NVIDIA GTX 3090 (or equivalent GPU with sufficient memory)

## Key Algorithms and Implementation

### 1. Multi-level Residual Adapters

The core of our approach is the multi-level residual adapter mechanism implemented in `CLIP/adapter4_3.py`. The `ClipAdapter` class applies lightweight transformations at multiple levels of the CLIP visual encoder:

```python
class ClipAdapter(nn.Module):
    def __init__(self, c_in, bottleneck=768):
        # Two-layer bottleneck architecture
        self.fc1 = nn.Sequential(nn.Linear(c_in, bottleneck, bias=False), nn.LeakyReLU())
        self.fc2 = nn.Sequential(nn.Linear(bottleneck, c_in, bias=False), nn.LeakyReLU())
```

The adapters are inserted at specific transformer layers (default: layers 6, 12, 18, 24) to progressively refine features:
- **Segmentation adapters** (`seg_adapters`): For pixel-level anomaly localization
- **Detection adapters** (`det_adapters`): For image-level anomaly classification

The adapted features are fused with the original features using a weighted combination:
```python
x = 0.8 * x + 0.1 * seg_adapt_out + 0.1 * det_adapt_out
```

### 2. Visual-Language Feature Alignment

The alignment loss (`AlignLoss` in `loss.py`) ensures that visual features align with text embeddings of normal and abnormal states:

- **Text Processors**: `TextProcessor` modules refine text embeddings using transformer blocks
- **Alignment Loss**: Supervised contrastive learning aligns image features with normal/abnormal text features
- **Multi-level Alignment**: Applied at multiple feature levels to ensure consistent alignment

### 3. Memory Bank Mechanism

In few-shot settings, a memory bank is constructed from support set features (`get_memory_bank_mask` in `train_few_4_3.py`):

- Normal samples from the support set are encoded to build a reference memory bank
- During inference, query features are compared with memory bank features using cosine similarity
- The minimum distance indicates anomaly likelihood

### 4. Loss Functions

The training combines multiple loss functions (`loss.py`):

- **Focal Loss**: For pixel-level segmentation, focusing on hard examples
- **Dice Loss**: For segmentation accuracy
- **BCE Loss**: For binary classification
- **Alignment Loss**: For visual-language feature alignment
- **Contrastive Loss**: For feature discrimination

## Data Preparation

### Pretrained Models

1. **CLIP Model**: Download ViT-L/14-336px from [OpenAI CLIP](https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt)
   - Place it under `CLIP/ckpt/` folder

2. **MVFA Checkpoints**: 
   - Few-shot: [Download](https://drive.google.com/file/d/1bV1yzPxJarTRfd8liMIwyHcGywTTEL2k/view?usp=sharing)
   - Zero-shot: [Download](https://drive.google.com/file/d/1nGhcK32CrkgTR5Rav6rNfptUHaASfRnU/view?usp=sharing)
   - Download and unzip under `ckpt/` folder

### Medical Anomaly Detection Benchmark

1. Download pre-processed benchmarks:
   - [Liver](https://drive.google.com/file/d/1xriF0uiwrgoPh01N6GlzE5zPi_OIJG1I/view?usp=sharing)
   - [Brain](https://drive.google.com/file/d/1YxcjcQqsPdkDO0rqIVHR5IJbqS9EIyoK/view?usp=sharing)
   - [Histopathology](https://drive.google.com/file/d/1hueVJZCFIZFHBLHFlv1OhqF8SFjUVHk6/view?usp=sharing)
   - [Retina RESC](https://drive.google.com/file/d/1BqDbK-7OP5fUha5zvS2XIQl-_t8jhTpX/view?usp=sharing)
   - [Retina OCT2017](https://drive.google.com/file/d/1GqT0V3_3ivXPAuTn4WbMM6B9i0JQcSnM/view?usp=sharing)
   - [ChestXray](https://drive.google.com/file/d/15DhnBAk-h6TGLTUbNLxP8jCCDtwOHAjb/view?usp=sharing)

2. Extract datasets to `data/` directory:

```bash
tar -xvf Liver.tar.gz
tar -xvf Brain.tar.gz
tar -xvf Histopathology_AD.tar.gz
tar -xvf Retina_RESC.tar.gz
tar -xvf Retina_OCT2017.tar.gz
tar -xvf Chest.tar.gz
```

### File Structure

```
Trick/
├── CLIP/
│   ├── adapter4_3.py          # Final adapter implementation
│   ├── clip.py                 # CLIP model loading
│   ├── model.py                # CLIP model definition
│   ├── tokenizer.py            # Text tokenization
│   ├── transformer.py          # Transformer blocks
│   ├── model_configs/          # Model configurations
│   └── ckpt/                   # Pretrained CLIP weights
├── dataset/
│   ├── medical_few.py          # Few-shot dataset loader
│   ├── medical_zero.py         # Zero-shot dataset loader
│   └── fewshot_seed/           # Few-shot data splits
├── train_few_4_3.py            # Final training script (few-shot)
├── train_zero_3.py             # Training script (zero-shot)
├── test_few.py                 # Testing script (few-shot)
├── test_zero.py                # Testing script (zero-shot)
├── loss.py                     # Loss functions
├── utils.py                    # Utility functions
├── prompt.py                   # Text prompts
└── requirements.txt            # Dependencies
```

## Usage

### Quick Start (Testing)

Test on a dataset with few-shot setting:

```bash
python test_few.py --obj Brain --shot 4
```

Available objects: `Brain`, `Liver`, `Retina_RESC`, `Retina_OCT2017`, `Chest`, `Histopathology`

### Training

#### Few-shot Training

Train with the final implementation:

```bash
python train_few_4_3.py --obj Brain --shot 4 --batch_size 4 --train_img_and_text --use_desc DESC --learning_rate 1e-3
```

Key parameters:
- `--obj`: Target object/dataset
- `--shot`: Number of few-shot samples (1, 2, 4, 8, 16)
- `--batch_size`: Training batch size
- `--train_img_and_text`: Train both image adapters and text processors
- `--use_desc`: Use description prompts (`DESC` or `PREFIX`)
- `--learning_rate`: Learning rate for text processors
- `--features_list`: Transformer layers to insert adapters (default: [6, 12, 18, 24])
- `--save_path`: Path to save checkpoints

#### Zero-shot Training

```bash
python train_zero_3.py --obj Brain
```

## Acknowledgement

We borrow some codes from [OpenCLIP](https://github.com/mlfoundations/open_clip) .

