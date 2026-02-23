# Image Generation Methods Evaluation Report

## Summary

- **Total Methods Evaluated**: 24
- **Methods with CQS Score**: 24

## Composite Quality Score (CQS)

The CQS combines multiple metrics into a single ranking score using z-score normalization:

```
CQS = 0.4 × z(FID) + 0.2 × z(LPIPS) + 0.2 × (1 - z(PA)) + 0.2 × (1 - z(fw-IoU))
```

Where **lower CQS is better**.

### Global Statistics (for z-score normalization)

| Metric | Mean | Std |
|--------|------|-----|
| FID | 111.81 | 17.55 |
| LPIPS | 0.4746 | 0.1791 |
| Pixel Accuracy | 71.70 | 14.10 |
| fw-IoU | 63.46 | 15.38 |

## Ranking Table

| Rank | Method | CQS | FID ↓ | LPIPS ↓ | SSIM ↑ | PA ↑ | fw-IoU ↑ | Images |
|------|--------|-----|-------|---------|--------|------|----------|--------|
| 1 | cycleGAN | -1.2315 | 92.65 | 0.2126 | 0.8689 | 88.62 | 83.64 | 187398 |
| 2 | flux_kontext | -1.0986 | 80.30 | 0.4063 | 0.5497 | 81.89 | 75.75 | 69900 |
| 3 | step1x_new | -0.9053 | 86.64 | 0.4318 | 0.5777 | 81.65 | 74.44 | 77343 |
| 4 | LANIT | -0.7063 | 106.24 | 0.3175 | 0.7733 | 85.16 | 79.84 | 223300 |
| 5 | StyleID | -0.4186 | 89.49 | 0.4456 | 0.6101 | 67.49 | 58.64 | 15533 |
| 6 | albumentations_weather | -0.3300 | 123.94 | 0.2745 | 0.7037 | 84.51 | 78.94 | 95700 |
| 7 | Weather_Effect_Generator | -0.2922 | 112.34 | 0.3422 | 0.6311 | 77.52 | 69.14 | 90364 |
| 8 | automold | -0.2374 | 121.12 | 0.3188 | 0.6706 | 80.94 | 74.57 | 95700 |
| 9 | step1x_v1p2 | -0.2120 | 91.63 | 0.5969 | 0.4020 | 68.21 | 58.71 | 119050 |
| 10 | TSIT | -0.1415 | 104.20 | 0.5119 | 0.4056 | 73.49 | 62.25 | 209250 |
| 11 | VisualCloze | -0.1271 | 99.34 | 0.5578 | 0.4247 | 69.35 | 61.09 | 65006 |
| 12 | augmenters | -0.0514 | 103.42 | 0.5308 | 0.3378 | 70.73 | 58.59 | 174375 |
| 13 | SUSTechGAN | -0.0224 | 147.49 | 0.1943 | 0.8894 | 89.21 | 84.54 | 127699 |
| 14 | cyclediffusion | 0.0124 | 138.77 | 0.2220 | 0.8158 | 83.08 | 75.65 | 110883 |
| 15 | IP2P | 0.0388 | 114.22 | 0.4696 | 0.5504 | 72.10 | 63.83 | 187398 |
| 16 | EDICT | 0.2079 | 145.93 | 0.2393 | 0.8029 | 82.67 | 75.09 | 40058 |
| 17 | Attribute_Hallucination | 0.2762 | 117.95 | 0.6076 | 0.3751 | 72.30 | 63.74 | 191400 |
| 18 | UniControl | 0.3713 | 114.90 | 0.7041 | 0.3254 | 70.34 | 61.51 | 187398 |
| 19 | CUT | 0.4302 | 119.38 | 0.5644 | 0.3448 | 66.87 | 56.62 | 60381 |
| 20 | Img2Img | 0.4887 | 120.25 | 0.5573 | 0.4334 | 65.03 | 55.04 | 124932 |
| 21 | Qwen-Image-Edit | 0.4979 | 111.41 | 0.6815 | 0.2967 | 62.34 | 52.44 | 41718 |
| 22 | cnet_seg | 1.1190 | 120.77 | 0.7346 | 0.2273 | 49.43 | 39.72 | 187398 |
| 23 | CNetSeg | 1.1190 | 120.77 | 0.7346 | 0.2273 | 49.43 | 39.72 | 187398 |
| 24 | stargan_v2 | 1.2128 | 100.28 | 0.7355 | 0.2023 | 28.45 | 19.57 | 187398 |

## Metric Descriptions

- **FID (Fréchet Inception Distance)**: Measures distribution similarity between generated and real images. Lower is better.
- **LPIPS (Learned Perceptual Image Patch Similarity)**: Measures perceptual difference using deep features. Lower is better.
- **SSIM (Structural Similarity Index)**: Measures structural similarity. Higher is better.
- **PA (Pixel Accuracy)**: Semantic segmentation consistency between original and generated. Higher is better.
- **fw-IoU (Frequency-weighted IoU)**: Class-weighted semantic consistency. Higher is better.
- **PSNR (Peak Signal-to-Noise Ratio)**: Measures reconstruction quality. Higher is better.

## Per-Domain Results (Selected Methods)

### TSIT

| Domain | FID | LPIPS | PA | fw-IoU | Images |
|--------|-----|-------|-------|--------|--------|
| cloudy | 118.48 | 0.4959 | N/A | N/A | 34875 |
| dawn_dusk | 115.11 | 0.5210 | N/A | N/A | 34875 |
| foggy | 116.80 | 0.5021 | N/A | N/A | 34875 |
| night | 78.79 | 0.5376 | N/A | N/A | 34875 |
| rainy | 89.16 | 0.5119 | N/A | N/A | 34875 |
| snowy | 106.89 | 0.5028 | N/A | N/A | 34875 |

### augmenters

| Domain | FID | LPIPS | PA | fw-IoU | Images |
|--------|-----|-------|-------|--------|--------|
| cloudy | 119.06 | 0.4687 | N/A | N/A | 34875 |
| foggy | 112.79 | 0.5475 | N/A | N/A | 34875 |
| rainy | 107.13 | 0.5795 | N/A | N/A | 34875 |
| snowy | 89.06 | 0.5277 | N/A | N/A | 69750 |

### Weather_Effect_Generator

| Domain | FID | LPIPS | PA | fw-IoU | Images |
|--------|-----|-------|-------|--------|--------|
| foggy | 113.44 | 0.1748 | 88.31 | 82.38 | 34875 |
| rainy | 104.34 | 0.2781 | 75.76 | 67.92 | 21354 |
| snowy | 116.23 | 0.5529 | 67.29 | 56.01 | 34135 |
