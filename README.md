<p align="center">
  <img src="assets/PRISM.png" alt="PRISM Logo" width="400">
</p>

# PRISM: Pipeline for Robust Image Similarity Metrics

[![Project Page](https://img.shields.io/badge/Project-AWARE-blue)](https://aware.github.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Citation

If you use this code in your research, please cite:

```bibtex
@article{AWARE2026,
  title     = {TODO: Paper Title},
  author    = {TODO: Authors},
  journal   = {IEEE Access},
  year      = {2026},
  doi       = {TODO: DOI}
}
```

## Overview

PRISM (Pipeline for Robust Image Similarity Metrics) is a comprehensive Python evaluation pipeline for comparing generated images against original reference images to assess the quality and realism of image-to-image translation or weather synthesis models. This repository is part of the [AWARE project](https://aware.github.io).

**Related Repositories:**
- [PROVE](https://github.com/carhartt21/PROVE) - Downstream semantic segmentation training and evaluation pipeline

## Features

- **Multiple Image Quality Metrics**: FID, SSIM, LPIPS, PSNR, Inception Score
- **Semantic Consistency Analysis**: Optional SegFormer-based evaluation for class-level agreement
- **Flexible Input Handling**: Support for different image formats and automatic pairing
- **Manifest Generation**: Automated manifest creation for large-scale multi-method evaluation ([helper scripts](helper/README.md))
- **Modular Architecture**: Easy addition of new metrics through plugin-style design
- **Batch Processing**: Efficient handling of large image datasets with progress tracking
- **Statistical Analysis**: Confidence intervals, significance testing, and distribution analysis
- **GPU Acceleration**: CUDA support for faster processing
- **Comprehensive Reporting**: JSON output with detailed per-image and summary statistics

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (optional, but recommended for faster processing)

### Setup

1. **Clone or extract the project:**
   ```bash
   cd image_evaluation_pipeline
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation:**
   ```bash
   python evaluate_generation.py --help
   ```

## Repository Structure

```
PRISM/
├── evaluate_generation.py    # Main evaluation script
├── semantic_consistency.py   # Semantic segmentation evaluation
├── config_paths.py           # Path configuration
├── setup.py                  # Package setup
├── metrics/                  # Metric implementations
│   ├── fid.py               # Fréchet Inception Distance
│   ├── ssim_metric.py       # Structural Similarity
│   ├── lpips_metric.py      # Learned Perceptual Similarity
│   └── psnr.py              # Peak Signal-to-Noise Ratio
├── utils/                    # Utility functions
├── helper/                   # Manifest generation helpers
├── configs/                  # Configuration files
├── scripts/                  # Batch processing scripts
└── tests/                    # Unit tests
```

## Quick Start

### Basic Usage

Evaluate generated images against reference images:

```bash
python evaluate_generation.py \
  --generated ./path/to/generated_images \
  --original ./path/to/original_images \
  --target ./path/to/target_domain_images \
  --metrics fid ssim lpips psnr \
  --output results.json

# Include semantic consistency
python evaluate_generation.py \
  --generated ./path/to/generated_images \
  --original ./path/to/original_images \
  --metrics fid psnr \
  --semantic-consistency \
  --semantic-model segformer-b3 \
  --output results_with_semantic.json
```

`--original` should contain the paired originals that correspond to each generated image (needed for SSIM/LPIPS/semantic checks), whereas `--target` points to an unpaired gallery sampled from the desired domain so that FID can compare distributions. If you already have stored FID statistics (`mu`, `sigma`, optional `n`), you can omit `--target` and use `--fid-stats stats/target_domain.npz` instead.

### Weather Image Translation Example

For weather-specific evaluation:

```bash
python evaluate_generation.py \
  --generated ./generated_weather \
  --original ./original_clear \
  --target ./target_weather \
  --metrics fid ssim lpips psnr is \
  --config configs/weather_eval.yaml \
  --batch-size 64 \
  --output weather_results.json \
  -v

# Weather translation with semantic focus
python evaluate_generation.py \
  --generated ./generated_clear2fog \
  --original ./original_clear \
  --target ./target_fog \
  --metrics fid lpips \
  --semantic-consistency \
  --output clear2fog_semantic.json \
  --device cuda
  --output clear2fog_semantic.json \
  --device cuda
```

### Precalculation Mode

Precalculate statistics (FID, Segmentation, LPIPS) for original and target datasets to speed up subsequent evaluations or for dataset analysis.

```bash
python evaluate_generation.py \
  --precalculate \
  --original ./path/to/original_images \
  --target ./path/to/target_domain_images \
  --stats-dir ./stats \
  --batch-size 32
```

In this mode:
- `--original` is required (stats will be computed for this directory).
- `--target` is required (stats will be computed for this directory).
- `--generated` is NOT used.
- Output stats are saved to `--stats-dir` (default: `stats/`).

## Usage Guide

### Command Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--generated` | Path to generated images directory | Required |
| `--original` | Path to reference/original images directory (paired with generated) | Required |
| `--target` | Path to unpaired target-domain images for FID | None |
| `--metrics` | Metrics to compute | `[fid, ssim, lpips, psnr, is]` |
| `--batch-size` | Batch size for processing | `32` |
| `--device` | Computation device (`cpu`, `cuda`, `auto`) | `auto` |
| `--pairs` | Pairing strategy (`auto`, `csv`) | `auto` |
| `--manifest` | CSV file for custom pairing | None |
| `--output` | Output file path | `results.json` |
| `--config` | Configuration file (YAML/JSON) | None |
| `--fid-stats` | NPZ file containing precomputed FID stats (mu, sigma[, n]) | None |
| `--verbose` | Verbosity level (`-v`, `-vv`) | `0` |
| `--semantic-consistency` | Enable SegFormer-based semantic metrics | `False` |
| `--semantic-model` | SegFormer backbone variant (`segformer-b0` … `segformer-b5`) | `segformer-b5` |
| `--semantic-device` | Device for semantic evaluator (`cpu`, `cuda`, `auto`) | `auto` |

### Configuration Files

You can use YAML or JSON configuration files to specify parameters:

**Example YAML config (configs/weather_eval.yaml):**
```yaml
generated: ./generated_weather
original: ./original_clear
target: ./target_weather
metrics: [fid, ssim, lpips, psnr]
batch_size: 64
device: auto
weather_categories: [fog, rain, snow, night, clear, cloudy]
output: weather_results.json
verbose: 1
image_size: [299, 299]
```

### Image Pairing Strategies

#### Automatic Pairing (default)
Images are paired by filename (ignoring extension):
```
generated/
  ├── image_001.png
  ├── image_002.jpg
  └── image_003.png

original/
  ├── image_001.jpg
  ├── image_002.png
  └── image_003.tiff
```

#### CSV Manifest Pairing
Create a CSV file with custom pairing:
```csv
gen_path,original_path
generated/fog_001.png,original/clear_001.jpg
generated/rain_002.png,original/sunny_002.png
```

Then use:
```bash
python evaluate_generation.py \
  --generated ./generated \
  --original ./original \
  --pairs csv \
  --manifest custom_pairs.csv \
  --output results.json
```

#### Automated Manifest Generation

For large-scale evaluation with multiple methods and domains, use the unified manifest generation script in the `helper/` directory:

```bash
# Generate manifests for all methods
python helper/generate_manifest.py --all \
  --generated-base /path/to/GENERATED_IMAGES \
  --original /path/to/originals \
  --output ./manifests

# Generate manifests only for methods without existing manifests
python helper/generate_manifest.py --all-missing

# Generate manifest for a single method
python helper/generate_manifest.py \
  --generated /path/to/GENERATED_IMAGES/CUT \
  --original /path/to/originals \
  -o ./manifests/CUT

# Generate a comprehensive report
python helper/generate_manifest_report.py \
  --manifest-dir ./manifests \
  -o ./manifests/REPORT \
  --format all
```

These scripts handle:
- **Domain normalization**: Maps varied naming conventions (e.g., `fog`, `foggy`, `clear_day2fog`) to canonical domains
- **Task type detection**: Distinguishes generation (clear→adverse) from restoration (adverse→clear) tasks
- **Dataset mapping**: Automatically identifies source datasets (ACDC, BDD100k, etc.)
- **Multi-format reports**: Text, Markdown, and JSON output formats

See [`helper/README.md`](helper/README.md) for detailed documentation.

## Supported Metrics

### Fréchet Inception Distance (FID)
- **Range**: [0, ∞) (lower is better)
- **What it measures**: Distance between Gaussian fits of Inception-v3 feature embeddings for original vs. generated samples.
- **Best when**: You need a holistic realism signal that correlates with human judgment across varied datasets; ideal for tracking progress while training or comparing different model checkpoints.
- **Data requirements**: Supply `--target <target_domain>` or `--fid-stats stats.npz` so FID can draw from the desired distribution.

### Structural Similarity Index (SSIM)
- **Range**: [-1, 1] (higher is better)
- **What it measures**: Luminance, contrast, and structural agreement in a sliding window.
- **Best when**: Evaluating deterministic translations or reconstructions where per-pixel fidelity matters (e.g., super-resolution or dehazing benchmarks).

### Learned Perceptual Image Patch Similarity (LPIPS)
- **Range**: [0, ∞) (lower is better)
- **What it measures**: Perceptual distance in deep feature space using networks such as AlexNet/VGG.
- **Best when**: Visual quality and perceptual alignment matter more than exact pixel match; useful for artistic or style-transfer tasks.

### Peak Signal-to-Noise Ratio (PSNR)
- **Range**: [0, ∞) (higher is better)
- **What it measures**: Logarithmic ratio between maximum signal power and reconstruction error (MSE).
- **Best when**: Quantifying low-level fidelity or compression artifacts; pairs naturally with SSIM for deterministic tasks.

### Inception Score (IS)
- **Range**: [1, ∞) (higher is better)
- **What it measures**: Confidence and diversity of class predictions from an Inception network on generated images only.
- **Best when**: You lack paired original images but still want a quick read on sample quality/diversity (e.g., unconditional GANs). Less reliable for domain-shifted data.

### Semantic Consistency (SegFormer)
- **Range**: 0–100 % for pixel accuracy, mIoU, and frequency-weighted IoU (higher is better)
- **What it measures**: Agreement between SegFormer segmentation masks for original vs. generated images, aggregated per class.
- **Best when**: Auditing whether content integrity survives style / weather / domain shifts (e.g., roads stay roads, pedestrians stay pedestrians). Enables fine-grained analysis of which classes degrade.

## Output Format

The evaluation results are saved in JSON format with the following structure:

```json
{
  "timestamp": "2025-07-31T14:30:00",
  "generated": "./generated_weather",
  "original": "./original_weather",
  "metrics": {
    "fid": {
      "count": 100,
      "mean": 15.23,
      "std": 2.45,
      "median": 14.8,
      "min": 10.2,
      "max": 22.1,
      "q25": 13.5,
      "q75": 16.9,
      "confidence_interval": {
        "alpha": 0.95,
        "lower": 14.75,
        "upper": 15.71
      },
      "normality_test": {
        "test_name": "Shapiro-Wilk",
        "statistic": 0.985,
        "p_value": 0.234,
        "is_normal": true
      }
    }
  },
  "per_image": {
    "image_001": {
      "fid": 14.5,
      "ssim": 0.82,
      "lpips": 0.15,
      "psnr": 28.3
    }
  }
}
```

## Adding Custom Metrics

The pipeline uses a plugin-based architecture for easy metric extension:

1. **Create a new metric file** in the `metrics/` directory:

```python
# metrics/my_metric.py
import torch

class Metric:
    name = "my_metric"

    def __init__(self, device="cpu"):
        self.device = device
        # Initialize your metric here

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
      # x: generated images (B, C, H, W)
      # y: original images (B, C, H, W)
        # Return: metric scores (B,)
        scores = []
        for i in range(x.size(0)):
            score = compute_your_metric(x[i], y[i])
            scores.append(score)
        return torch.stack(scores)
```

2. **The metric is automatically discovered** and can be used:

```bash
python evaluate_generation.py --metrics my_metric ssim fid
```

## Testing

Run the test suite to verify installation:

```bash
# Install test dependencies
pip install pytest pytest-mock

# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_metrics.py -v

# Run with coverage (if installed)
pytest tests/ --cov=.
```

## Performance Optimization

### GPU Acceleration
- Automatic GPU detection with `--device auto`
- Force GPU usage with `--device cuda`
- Batch processing for efficient GPU utilization

### Memory Management
- Adjust `--batch-size` based on available GPU memory
- Typical values: 16-32 for 8GB GPU, 64-128 for 16GB+ GPU

### Large Dataset Processing
```bash
# Process large datasets efficiently
python evaluate_generation.py \
  --generated ./large_dataset/generated \
  --original ./large_dataset/original \
  --batch-size 128 \
  --device cuda \
  --metrics fid ssim \
  --output large_results.json
```

## Troubleshooting

### Common Issues

**1. CUDA out of memory**
```bash
# Solution: Reduce batch size
python evaluate_generation.py --batch-size 16 --device cuda
```

**2. No images found**
```bash
# Check supported formats: PNG, JPG, JPEG, TIFF, BMP
ls ./your_image_directory/
```

**3. Filename pairing issues**
```bash
# Use verbose mode to see pairing warnings
python evaluate_generation.py -v --generated ./gen --original ./original
```

**4. Import errors**
```bash
# Reinstall dependencies
pip install --upgrade -r requirements.txt
```

### Logging

Enable detailed logging for debugging:

```bash
# Basic verbose mode
python evaluate_generation.py -v

# Very verbose mode with line numbers
python evaluate_generation.py -vv
```

## API Usage

You can also use the pipeline programmatically:

```python
from pathlib import Path
from utils.image_io import load_and_pair_images
from utils.stats import summarise_metrics
from metrics import registry

# Load and pair images
pairs = load_and_pair_images(
    gen_dir=Path("./generated"),
  original_dir=Path("./original")
)

# Initialize metrics
metrics = registry.build(["fid", "ssim"], device="cuda")

# Evaluate
results = {}
for gen_tensor, original_tensor, name in pairs:
    for metric in metrics:
    score = metric(gen_tensor.unsqueeze(0), original_tensor.unsqueeze(0))
        results.setdefault(name, {})[metric.name] = float(score)

# Summarize
summary = summarise_metrics(results)
print(summary)
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass: `pytest tests/`
5. Submit a pull request

## License

This project is provided as-is for research and educational purposes.

## Citation

If you use PRISM in your research, please cite:

```bibtex
@software{prism_image_metrics,
  title={PRISM: Pipeline for Robust Image Similarity Metrics},
  author={Christoph Gerhardt},
  year={2025},
  url={https://github.com/your-repo/image-evaluation-pipeline}
}
```

## Acknowledgments

- Built with PyTorch and TorchMetrics
- LPIPS implementation from [richzhang/PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity)
- FID implementation based on [mseitzer/pytorch-fid](https://github.com/mseitzer/pytorch-fid)

### Summarizing Results

The `helper/summarize_results.py` script is used to aggregate and analyze evaluation results, including calculating a Composite Quality Score (CQS) for ranking models.

#### Usage

```bash
# Summarize all results in a directory
python helper/summarize_results.py --results-dir ./results

# Summarize specific result files
python helper/summarize_results.py \
  --results-files result1.json result2.json result3.json \
  --output summary.json
```

#### Features
- **Input**: Accepts directories of JSON result files or individual files
- **Output**: Generates JSON reports with method rankings and statistics
- **Composite Quality Score (CQS)**: Weighted combination of FID, LPIPS, SSIM, PSNR, and semantic metrics for model ranking

This script is particularly useful for comparing the performance of different models or configurations in a standardized way.

### Visualizing Results

The `helper/visualize_results.py` script generates comprehensive diagrams and visualizations from evaluation results using matplotlib and seaborn.

#### Usage

```bash
# Generate plots for all results in a directory
python helper/visualize_results.py --results-dir ./results --output-dir ./plots

# Visualize specific result files
python helper/visualize_results.py \
  --results-files result1.json result2.json \
  --output-dir ./visualizations
```

#### Generated Visualizations
- **Method comparison plots**: Bar charts comparing methods across all metrics
- **Metric distributions**: Box plots showing value distributions
- **Correlation heatmaps**: Relationships between different metrics
- **Domain-wise analysis**: Heatmaps showing metrics across weather domains
- **Radar plots**: Multi-dimensional method comparison
- **Scatter plot matrices**: Pairwise metric relationships

The script saves all plots as PNG files and generates a summary report.
