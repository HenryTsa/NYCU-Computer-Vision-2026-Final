# NYCU Computer Vision 2026 — Final Project
## Image Matching Challenge 2025 (IMC2025)
## Group member
- Student ID: 314552047
- Student ID: 314552048
- Student ID: 314581009
- Student ID: 314551055 

## Introduction

This project is our solution for the [Kaggle Image Matching Challenge 2025](https://www.kaggle.com/competitions/image-matching-challenge-2025), submitted as part of the NYCU Computer Vision course final project.

The task is **Structure from Motion (SfM)**: given a set of unordered images of a scene, predict the camera rotation matrix and translation vector for each image.

Our approach builds upon the **1st-place solution** of IMC2025, with a key modification replacing the MASt3R Hybrid matcher with **VGGT (Visual Geometry Grounded Deep Structure from Motion)** as the point tracking matcher. VGGT's tracking head uses a large Vision Transformer backbone to track keypoints across image pairs, yielding significantly better matches in challenging scenes such as stairways.

![Method Overview](method_overview.jpg)

### Key Components

| Component | Description |
|-----------|-------------|
| **Shortlist Generator** | Ensemble of MASt3R-ASMK retrieval, MASt3R-SPoC, DINOv2, and ISC global descriptors |
| **Keypoint Extractor** | LightGlue-ALIKED (4096 kpts) + MagicLeap SuperPoint (4096 kpts) |
| **Point Tracking Matcher** | **VGGT_FIX** — fine-tuned VGGT-1B tracker (`model_tracker_fixed_e20.pt`) |
| **Reconstruction** | COLMAP incremental mapping |

---

## Environment Setup

### Requirements

- Python 3.11
- CUDA-capable GPU (≥ 16 GB VRAM recommended)
- Conda

### 1. Create Conda Environment

```bash
conda create -n imc2025 python=3.11
conda activate imc2025
```

### 2. Install PyTorch

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 3. Install ns64_imc2025lib

Download the wheel from the Kaggle dataset `ns6464/ns64-imc2025lib` and install:

```bash
pip install --no-deps ns64_imc2025lib-0.1.50-py3-none-any.whl
pip install -r requirements.txt  # other dependency wheels
```
 Due to the the storage limit(~72GB), we don't push entire library to github.
### 4. Download Model Weights

Place model weights under `extra/pretrained_models/`:

```
extra/pretrained_models/
├── mast3r/
│   └── MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
├── mast3r_retrieval/
│   ├── MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_trainingfree.pth
│   └── MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_codebook.pkl
├── vggt/
│   └── model_tracker_fixed_e20.pt          ← VGGT_FIX fine-tuned tracker
├── isc/
│   └── isc_ft_v107.pth.tar
└── research_only/
    └── magicleap/
        └── superpoint_v1.pth
```

Also symlink the ALIKED weight:
```bash
mkdir -p extra/kagglehub/aliked-n16
ln -s /path/to/aliked-n16.pth extra/kagglehub/aliked-n16/aliked-n16.pth
```

---
## Dataset Download

  Install the Kaggle CLI and set up your API key:

  ```bash
  pip install kaggle
  ```
  https://www.kaggle.com/settings → API → Create New Token to download kaggle.json
  ``` bash
  mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/kaggle.json
  chmod 600 ~/.kaggle/kaggle.json
  ```
  ### Kaggle Datasets
  ``` bash
  mkdir -p input && cd input
  ```
  ### Pipeline library and dependency wheels
  ``` bash
  kaggle datasets download -d ns6464/ns64-imc2025lib --unzip -p ns64-imc2025lib
  ``` 
  ### IMC2025 pretrained models（MASt3R、ISC、VGGT_FIX ...）
  ``` bash
  kaggle datasets download -d ns6464/imc2025models --unzip -p imc2025models
  ``` 
  ### IMC2023 pretrained models（SuperPoint ...）
  ``` bash
  kaggle datasets download -d ns6464/imc2023models --unzip -p imc2023models
  ``` 
  ### GLOMAP executable file
  ``` bash
  kaggle datasets download -d ns6464/glomap --unzip -p glomap

  cd ..

  Kaggle Models（ALIKED、LightGlue、DINOv2）

  kaggle models instances versions download \
    oldufo/aliked/pyTorch/aliked-n16/1 \
    -p input/kagglehub/aliked-n16 --unzip

  kaggle models instances versions download \
    oldufo/lightglue/pyTorch/aliked/1 \
    -p input/kagglehub/lightglue-aliked --unzip

  kaggle models instances versions download \
    metaresearch/dinov2/pyTorch/base/1 \
    -p input/kagglehub/dinov2-base --unzip
  ```
  ### Competition testing file
  ``` bash
  kaggle competitions download -c image-matching-challenge-2025 \
    -p input/competition --unzip
  ```
## Usage

### Local Testing (Single GPU)

```bash
conda activate imc2025

NS64LIB=/path/to/anaconda3/envs/imc2025/lib/python3.11/site-packages/ns64_imc2025lib

CUDA_VISIBLE_DEVICES=1 \
DEFAULT_MODEL_LIST_PATH=./input/ns64-imc2025lib/models.yaml \
DEFAULT_DATASET_DIR=./input/competition \
DEFAULT_TMP_DIR=/tmp/imc2025 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=$NS64LIB:$PYTHONPATH \
python3.11 -m ns64_imc2025lib.kernel -c config.yaml \
  -d imc2025train --datasets stairs
```

> **Tip:** Use `CUDA_VISIBLE_DEVICES=1` to specify which GPU to use. The pipeline loads ~16 GB of VRAM total (MASt3R + DINOv2 + VGGT_FIX).

### Kaggle Submission

1. Push this notebook to Kaggle using the Kaggle API:

```bash
KAGGLE_API_TOKEN=<your_token> kaggle kernels push
```

2. The notebook will run automatically on Kaggle's T4 x2 environment (no-internet mode).

3. Required Kaggle datasets (add in `kernel-metadata.json`):
   - `ns6464/glomap`
   - `ns6464/imc2023models`
   - `ns6464/imc2025models`
   - `ns6464/ns64-imc2025lib`
   - Competition: `image-matching-challenge-2025`

### Pipeline Config Overview

The key pipeline config (`config.yaml`) sets the **VGGT_FIX** as the point tracking matcher:

```yaml
point_tracking_matchers:
  - type: vggt
    impl_version: v2
    local_features:
      - type: lightglue_aliked     # ALIKED: 4096 keypoints, resize 1280
      - type: magicleap_superpoint # SuperPoint: 4096 keypoints, resize 1600
    vggt:
      model:
        pretrained_model: VGGT_FIX
      load_fixed_weight: true
      use_custom_vggt: false
      target_size: 518
      conf_score_threshold: 0.2
      vis_score_threshold: 0.2
      filtering_method: "conf&vis"
      min_matches: 15
```

---

## Performance Snapshot

### Leaderboard Score

![Leaderboard](leaderboard.jpg)



> Results on the IMC2025 public leaderboard. VGGT_FIX yields a **+9.18** improvement on the `stairs` scene compared to the MASt3R Hybrid baseline.


<!--
## Method Details

### Why VGGT?

MASt3R Hybrid uses semi-dense matching by running the MASt3R decoder on every image pair, which is accurate but slow and memory-intensive. **VGGT** replaces this with a tracking-based approach:

1. **Keypoints** from ALIKED + SuperPoint are extracted from image₁
2. **VGGT's track head** (a correlation-based iterative tracker built on a 1B-parameter ViT backbone) predicts where each keypoint appears in image₂
3. Matches are filtered by **confidence** and **visibility** scores

This is faster per pair while achieving substantially better results on texturally challenging scenes.

### VGGT_FIX

`VGGT_FIX` (`model_tracker_fixed_e20.pt`) is a fine-tuned version of the base VGGT-1B model specifically optimized for the tracking task. It is loaded via `torch.load()` + `load_state_dict()` and is then **slimmed** (camera head, point head, and depth head are removed) to reduce VRAM usage to ~10 GB.
-->

## Repository Structure

```
.
├── imc2025-1st-place-solution.ipynb   # Kaggle notebook
├── config.yaml                         # Local pipeline config (VGGT_FIX)
├── kernel-metadata.json                # Kaggle kernel metadata
└── README.md
```

---

## References

- [IMC2025 Kaggle Competition](https://www.kaggle.com/competitions/image-matching-challenge-2025)
- [MASt3R: Grounding Image Matching in 3D](https://github.com/naver/mast3r)
- [VGGT: Visual Geometry Grounded Deep Structure from Motion](https://github.com/facebookresearch/vggt)
- [LightGlue](https://github.com/cvg/LightGlue)
- [ALIKED](https://github.com/Shiaoming/ALIKED)
