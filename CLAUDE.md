# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

DiffMSR (Diffusion Model for Multi-Contrast MRI Super-Resolution) is a CVPR 2024 paper implementation for MRI super-resolution. The model uses a two-stage training approach with diffusion models operating in a compact latent space, combined with a Prior-Guide Large Window Transformer (PLWformer) decoder.

## IMPORTANT: Dataset Setup Required

**The dataset paths in the config files are placeholders and do NOT exist in the repository.** The training/testing scripts will fail if you don't prepare the data first.

### Dataset Paths Referenced (NOT included):
- `mri_data_complex/mc_brain/train` (training data)
- `mri_data_complex/mc_brain/valid` (validation data)
- `mri_data_complex/dc_mask.mat` (undersampling mask)

### What IS Included:
- `complex_data_demo/fastMRI/train/` - 8 sample .mat files for testing
- `complex_data_demo/fastMRI/valid/` - 2 sample .mat files for testing
- `complex_data_demo/dc_mask/lr_2x.mat` and `lr_4x.mat` - Undersampling masks
- `complex_data_demo/fastMRI_process.m` - MATLAB script to process FastMRI DICOM data
- `complex_data_demo/dc_mask/get_dc_mask.m` - Script to generate undersampling masks

### Setup Options:

**Option 1: Use demo data (for testing the code)**

Modify the config files (`options/train_DiffMSR_S1_x4.yml`, etc.) to point to demo data:
```yaml
datasets:
  train:
    dataroot_gt: complex_data_demo/fastMRI/train
    dataroot_lq: complex_data_demo/fastMRI/train
    dataroot_mask: "complex_data_demo/dc_mask/lr_4x.mat"
  val_1:
    dataroot_gt: complex_data_demo/fastMRI/valid
    dataroot_lq: complex_data_demo/fastMRI/valid
    dataroot_mask: "complex_data_demo/dc_mask/lr_4x.mat"
```

**Option 2: Prepare your own data (for actual training)**

1. Download FastMRI dataset from https://fastmri.med.nyu.edu/
2. Use the provided MATLAB script `complex_data_demo/fastMRI_process.m` to convert DICOM files to .mat format
   - This script processes multi-contrast knee MRI data (T1 and T2)
   - Generates .mat files with variables: `T1`, `T2`, `T1_128`, `T2_128`, `T1_64`, `T2_64`
3. Create the directory structure: `mri_data_complex/mc_brain/train` and `mri_data_complex/mc_brain/valid`
4. Place processed .mat files in the appropriate directories
5. Generate undersampling masks using `complex_data_demo/dc_mask/get_dc_mask.m` or use provided ones

### Data Format:
The .mat files must contain:
- Complex-valued MRI images (real + imaginary components)
- Multi-contrast data (e.g., T1 and T2 weighted images)
- Multiple resolutions (256x256 GT, 128x128, 64x64 for 4x SR)
- Variables accessed in code: `T1`, `T2`, `T2_64` (see `diffmsr_paired_dataset.py:105-127`)

### No Automatic Downloads:
The codebase does NOT automatically download datasets. The `download_util.py` files are only used for downloading pretrained model weights, not datasets.

### Using Kaggle MRI Super-Resolution Dataset:

If you're using the Kaggle MRI Super-Resolution Challenge dataset (low-field 64mT → high-field 3T T1-weighted brain MRI), see **`KAGGLE_DATASET_GUIDE.md`** for:
- Complete preprocessing pipeline using `preprocess_kaggle_to_diffmsr.py`
- How to convert NIfTI volumes to .mat format
- Handling 200-slice volumes and train/val splitting
- Inference and submission generation

**Quick start:**
```bash
python preprocess_kaggle_to_diffmsr.py \
    --input /path/to/kaggle/data \
    --output mri_data_complex/mc_brain
```

## Key Architecture Components

### Two-Stage Training Pipeline

**Stage 1 (S1)**: Base SR model training
- Network: `DiffMSR_S1` (S1_arch.py)
- Model: `DiffMSRS1Model`
- Purpose: Train the foundational super-resolution network
- Output: Pretrained weights used as input to Stage 2

**Stage 2 (S2)**: Diffusion-based refinement
- Network: `DiffMSR_S2` (S2_arch.py)
- Model: `DiffMSRS2Model`
- Purpose: Add diffusion model to generate high-frequency prior knowledge
- Requires: Stage 1 pretrained weights (`pretrain_network_S1`)
- Components: Uses both S1 network (frozen) and S2 network (trainable) with knowledge distillation loss

### Module Organization

The codebase is organized into two parallel structures:

1. **basicsr/**: Framework foundation (from BasicSR)
   - Generic architectures, models, data loaders, losses, utilities
   - Provides base classes: `SRModel`, registry systems, data handling

2. **DiffMSR_Main/**: Project-specific implementations
   - `archs/`: DiffMSR architectures
     - `S1_arch.py`: Stage 1 network with Prior-Guide FeedForward blocks and window-based attention
     - `S2_arch.py`: Stage 2 network integrating DDPM diffusion model from `ldm/` module
     - `CATL.py`: Cross-Attention Transformer Layer
     - `arch_util.py`: Utility functions for architectures
   - `models/`: Training/inference logic
     - `DiffMSR_S1_model.py`: Stage 1 model with data consistency (DC) layer for k-space processing
     - `DiffMSR_S2_model.py`: Stage 2 model with diffusion + knowledge distillation
   - `data/`: Dataset handling
     - `diffmsr_paired_dataset.py`: Multi-contrast MRI paired dataset with FFT/k-space operations
   - `train_pipeline.py`: Main training loop with dataloader, validation, checkpointing

3. **ldm/**: Latent diffusion model components
   - `ddpm.py`: DDPM (Denoising Diffusion Probabilistic Model) implementation
   - `ddim.py`: DDIM (Denoising Diffusion Implicit Model) sampler
   - Used by Stage 2 architecture for generating prior knowledge

4. **metrics/**: Evaluation metrics (PSNR, SSIM, LPIPS, DISTS)

### Data Processing Details

- **Input format**: Complex-valued MRI data with 2 channels (real/imaginary or magnitude/phase)
- **K-space operations**: FFT2D/IFFT2D transforms and data consistency (DC) layer enforcement
- **Masking**: Uses undersampling masks from `.mat` files (`dataroot_mask`)
- **Augmentation**: Horizontal flip, rotation during training

## Common Development Tasks

### Training Commands

**Before training**: Update the dataset paths in config files to point to your actual data (see "IMPORTANT: Dataset Setup Required" section above).

Train Stage 1 (foundational SR network):
```bash
CUDA_VISIBLE_DEVICES=0 python DiffMSR_Main/train.py -opt options/train_DiffMSR_S1_x4.yml
```

Train Stage 2 (diffusion refinement):
```bash
CUDA_VISIBLE_DEVICES=0 python DiffMSR_Main/train.py -opt options/train_DiffMSR_S2_x4.yml
```

**Important notes**:
- Update config dataset paths before running (they are placeholders by default)
- Stage 2 requires Stage 1 pretrained weights at `experiments/Stage_one/models/net_g_*.pth`
- With demo data (8 training samples), this is only for testing the pipeline, not real training

### Testing

**Before testing**: Update dataset paths in `options/test.yml` and ensure pretrained model paths are correct.

Run inference on validation set:
```bash
python3 DiffMSR_Main/test.py -opt options/test.yml
```

The test config expects:
- `pretrain_network_S1`: Path to Stage 1 pretrained weights
- `pretrain_network_g`: Path to Stage 2 pretrained weights
- Dataset paths updated to your data location

### Configuration Files

All YAML config files are in `options/`:
- `train_DiffMSR_S1_x4.yml`: Stage 1 training config
- `train_DiffMSR_S2_x4.yml`: Stage 2 training config (references S1 weights)
- `test.yml`: Inference config

### Key Configuration Parameters

**Network Architecture** (both stages):
- `inp_channels: 2` / `out_channels: 2`: Complex MRI data (real/imaginary)
- `dim: 32`: Base channel dimension
- `num_blocks: [6,6,6,6]`: Number of transformer blocks per stage
- `heads: [4,4,4,4]`: Attention heads per stage
- `n_encoder_res: 9`: Number of residual encoder blocks

**Stage 2 Specific**:
- `timesteps: 8` (train) / `4` (test): Number of diffusion steps
- `linear_start: 0.1`, `linear_end: 0.99`: Noise schedule parameters
- `n_denoise_res: 1`: Denoising residual blocks
- `kd_opt`: Knowledge distillation loss config (temperature: 0.15)

**Data Consistency**:
- `dataroot_mask`: Path to undersampling mask (.mat file)
- Applied via DC layer in both S1 and S2 models for k-space enforcement

### Dependencies

Install required packages:
```bash
pip install -r requirements.txt
```

Key dependencies:
- PyTorch >= 1.8
- facexlib, gfpgan (face restoration libs, inherited from BasicSR)
- torchvision, opencv-python, Pillow, numpy, tqdm

### Modifying the Architecture

When editing network architectures:

1. **Stage 1 changes**: Modify `DiffMSR_Main/archs/S1_arch.py`
   - Key classes: `DiffMSR_S1`, `PG_FeedForward`, `PG_LargeKernelAttention`
   - Register with `@ARCH_REGISTRY.register()`

2. **Stage 2 changes**: Modify `DiffMSR_Main/archs/S2_arch.py`
   - Integrates diffusion: imports `from ldm.ddpm import DDPM`
   - Key classes: `DiffMSR_S2`, inherits S1 components plus diffusion layers

3. **Model logic changes**: Edit `DiffMSR_Main/models/DiffMSR_S*_model.py`
   - Both inherit from `basicsr.models.sr_model.SRModel`
   - Override: `feed_data()`, `optimize_parameters()`, `validation()`
   - S1: Basic SR with DC layer
   - S2: Adds diffusion forward/reverse process + KD loss

### Adding New Datasets

1. Create dataset class in `DiffMSR_Main/data/` inheriting from `torch.utils.data.Dataset`
2. Register with `@DATASET_REGISTRY.register()`
3. For MRI data: implement FFT/IFFT transforms and k-space mask loading
4. Update config YAML `datasets` section with new `type` and data paths

### Output Locations

- **Experiments**: `experiments/{experiment_name}/`
  - Models: `experiments/{experiment_name}/models/net_g_*.pth`
  - Logs: `experiments/{experiment_name}/log/`
  - Visualizations: `experiments/{experiment_name}/visualization/`
- **Tensorboard**: `tb_logger/{experiment_name}/`

### Important Implementation Notes

1. **Two-network loading in S2**: Stage 2 model loads both `network_g` (S2) and `network_S1` (frozen S1)
   - Set `ignore_resume_networks: network_S1` to prevent S1 from being updated during resume

2. **Data consistency enforcement**: Both stages apply DC layer to enforce k-space measurements
   - Implemented in `DC_layer()` function using FFT/IFFT transforms
   - Ensures predictions are consistent with acquired k-space data

3. **Knowledge distillation**: S2 uses KD loss to transfer knowledge from S1 to S2
   - `kd_opt` in config specifies temperature parameter

4. **Multi-contrast MRI**: Expects paired multi-contrast images in the dataset
   - GT and LQ can be from same folder (dataset generates LQ via undersampling)

5. **Validation frequency**: Set `val_freq` in config (e.g., `5e3` = every 5000 iterations)

6. **EMA weights**: Both stages use exponential moving average (`ema_decay: 0.999`)
   - Final models saved as `params_ema`

## Inference and Kaggle Submission

### Complete Inference Pipeline

After training, you can run inference on test data and create Kaggle submissions. The workflow is:

**1. Preprocess test data** (NIfTI -> .mat format):
```bash
python preprocess_kaggle_to_diffmsr.py \
    --input ./test \
    --output mri_data_complex/mc_brain_test \
    --train-split 1.0
```

**2. Run inference** (Stage 2 model recommended):
```bash
CUDA_VISIBLE_DEVICES=0 python DiffMSR_Main/test.py -opt options/test_kaggle.yml
```

**3. Create Kaggle submission CSV**:
```bash
python create_kaggle_submission.py \
    --input experiments/kaggle_mri_S2_x4_test/visualization/Brain_test \
    --output submission.csv \
    --verify
```

### Inference Configuration Files

- `options/test_kaggle.yml`: For Stage 2 model (recommended)
- `options/test_kaggle_s1.yml`: For Stage 1 model only

Update these configs to point to:
- Trained model weights: `pretrain_network_g` and `pretrain_network_S1`
- Test data directory: `dataroot_gt` and `dataroot_lq`

### Output Format

**Model outputs**:
- **Location**: `experiments/{experiment_name}/visualization/{dataset_name}/`
- **Format**: PNG images (256x256 pixels, grayscale magnitude)
- **Files**: One per slice (e.g., `sample_019_slice_050.png`)

**Kaggle submission CSV**:
- **Columns**: `row_id`, `prediction`
- **row_id format**: `sample_XXX_slice_YYY`
- **prediction**: Base64-encoded PNG (179 x 221 pixels, resized from 256x256)
- **Expected rows**: 200 per test sample

### Verification

Before uploading to Kaggle:
```bash
python verify_submission.py submission.csv
```

This checks:
- Correct CSV format (columns, encoding)
- 200 slices per sample
- No missing slice indices
- Valid base64-encoded predictions
- Correct image dimensions (179x221)

### Complete Guide

See **`INFERENCE_GUIDE.md`** for:
- Detailed step-by-step instructions
- Expected runtime and performance tips
- Troubleshooting common issues
- Visual quality checks
- Batch processing for large test sets

## File Path Warnings

The architecture files contain hardcoded absolute paths:
- `S1_arch.py:2`: `/disk1/lgy/CVPR2024/DiffMSR_Main/DiffMSR_Main/archs/`
- `S2_arch.py:3`: `/disk1/lgy/CVPR2024/DiffMSR_Main-SRGAN/DiffMSR_Main/archs/`

These `sys.path.append()` calls may cause issues. The imports should work without them since the modules are properly structured. Consider removing or updating these paths if encountering import errors.
