# Kaggle MRI Super-Resolution Dataset Setup for DiffMSR

This guide explains how to use the Kaggle MRI Super-Resolution Challenge dataset with DiffMSR.

## Dataset Overview

**Source**: https://www.kaggle.com/competitions/mri-super-resolution-challenge-cs-gy-9223/data

**Task**: Super-resolve low-field (64mT) T1-weighted brain MRI to high-field (3T) quality

### Volume Specifications

| Type | Shape | Voxel Size | # Slices | Slice Shape |
|------|-------|------------|----------|-------------|
| Low-field (64mT) | 112 × 138 × 40 | 1.6 × 1.6 × 5.0 mm | 40 | 112 × 138 |
| High-field (3T) | 179 × 221 × 200 | 1.0 × 1.0 × 1.0 mm | 200 | 179 × 221 |

**Training Data**:
- 18 paired samples
- 3600 slices total (18 samples × 200 slices)
- Format: NIfTI (.nii.gz)

**Important**: High-field volumes are registered to low-field space. This means spatial correspondence is maintained between the two modalities.

## Differences from Original DiffMSR Dataset

| Aspect | Original DiffMSR | Kaggle Dataset |
|--------|------------------|----------------|
| Format | .mat files (complex-valued) | NIfTI (magnitude-only) |
| Contrast | Multi-contrast (T1 + T2) | Single-contrast (T1) |
| Resolution | 64×64 → 256×256 | 112×138 → 179×221 |
| Data type | Complex k-space data | Real-valued magnitude |
| Slice count | 2D slices | 3D volumes (200 slices) |

## Preprocessing Pipeline

### Step 1: Install Dependencies

```bash
pip install nibabel scipy tqdm pandas
```

### Step 2: Run Preprocessing

The provided `preprocess_kaggle_to_diffmsr.py` script will:
1. Load paired low-field and high-field NIfTI volumes
2. Interpolate low-field from 40 → 200 slices to match high-field
3. Extract all 200 2D slices from each volume
4. Resize to DiffMSR standard sizes (64×64 LQ, 256×256 GT)
5. Convert to .mat format with simulated complex data
6. Split into train/validation sets (90/10 by default)

**Usage:**

```bash
# Basic usage (assumes data in /path/to/kaggle/data/train/)
python preprocess_kaggle_to_diffmsr.py \
    --input /path/to/kaggle/data \
    --output mri_data_complex/mc_brain

# With custom parameters
python preprocess_kaggle_to_diffmsr.py \
    --input /path/to/kaggle/data \
    --output mri_data_complex/mc_brain \
    --gt-size 256 \
    --lq-size 64 \
    --train-split 0.85 \
    --seed 42
```

**Expected output:**
```
mri_data_complex/mc_brain/
├── train/
│   ├── sample_001_slice_000.mat
│   ├── sample_001_slice_001.mat
│   ├── ...
│   └── sample_015_slice_199.mat  (~3000 files for 15 samples × 200 slices)
└── valid/
    ├── sample_016_slice_000.mat
    ├── ...
    └── sample_018_slice_199.mat  (~600 files for 3 samples × 200 slices)
```

### Step 3: Verify Preprocessing

```bash
# Check number of files
ls mri_data_complex/mc_brain/train/*.mat | wc -l
ls mri_data_complex/mc_brain/valid/*.mat | wc -l

# Inspect a sample .mat file (in Python)
python -c "
import scipy.io as sio
data = sio.loadmat('mri_data_complex/mc_brain/train/sample_001_slice_000.mat')
print('Keys:', data.keys())
print('T2 shape:', data['T2'].shape)
print('T2_64 shape:', data['T2_64'].shape)
"
```

Expected output:
```
Keys: dict_keys(['__header__', '__version__', '__globals__', 'T2', 'T2_64', 'T2_128', 'T1', 'T1_64', 'T1_128'])
T2 shape: (256, 256)
T2_64 shape: (64, 64)
```

## Training Configuration

### Update Config Files

Edit `options/train_DiffMSR_S1_x4.yml`:

```yaml
# general settings
name: kaggle_mri_S1_x4
model_type: DiffMSRS1Model
scale: 4
num_gpu: auto
manual_seed: 0

gt_size: 256

# dataset and data loader settings
datasets:
  train:
    name: MCSR
    type: MCSRPairedDataset
    dataroot_gt: mri_data_complex/mc_brain/train
    dataroot_lq: mri_data_complex/mc_brain/train
    dataroot_mask: "complex_data_demo/dc_mask/lr_4x.mat"
    io_backend:
      type: disk

    gt_size: 256
    use_hflip: true
    use_rot: true

    # data loader
    num_worker_per_gpu: 4
    batch_size_per_gpu: 4  # Adjust based on GPU memory
    dataset_enlarge_ratio: 100
    prefetch_mode: ~

  val_1:
    name: KaggleMRI
    type: MCSRPairedDataset
    dataroot_gt: mri_data_complex/mc_brain/valid
    dataroot_lq: mri_data_complex/mc_brain/valid
    dataroot_mask: "complex_data_demo/dc_mask/lr_4x.mat"
    io_backend:
      type: disk

# Network, training, validation settings remain the same...
```

Edit `options/train_DiffMSR_S2_x4.yml` similarly, plus add:

```yaml
# path
path:
  pretrain_network_g: experiments/kaggle_mri_S1_x4/models/net_g_*.pth
  pretrain_network_S1: experiments/kaggle_mri_S1_x4/models/net_g_*.pth
  # ... rest of config
```

## Training

### Stage 1: Base SR Model

```bash
CUDA_VISIBLE_DEVICES=0 python DiffMSR_Main/train.py -opt options/train_DiffMSR_S1_x4.yml
```

**Expected timeline** (on single GPU):
- ~3000 training slices × 100 enlargement ratio = 300K virtual samples
- 500K iterations total
- With batch size 4: ~2-3 days on RTX 3090

**Monitor training:**
```bash
# View logs
tail -f experiments/kaggle_mri_S1_x4/log/train_kaggle_mri_S1_x4_*.log

# Tensorboard
tensorboard --logdir experiments/kaggle_mri_S1_x4/tb_logger
```

### Stage 2: Diffusion Refinement

After Stage 1 completes:

```bash
CUDA_VISIBLE_DEVICES=0 python DiffMSR_Main/train.py -opt options/train_DiffMSR_S2_x4.yml
```

## Inference on Test Data

### Step 1: Create Custom Test Script

Since the original test script expects the same format, create `test_kaggle.py`:

```python
"""
Test DiffMSR on Kaggle test data and generate submission
"""
import sys
import nibabel as nib
import numpy as np
import torch
import scipy.io as sio
from pathlib import Path
from scipy.ndimage import zoom
from extract_slices import create_submission_df, load_nifti

# Add DiffMSR to path
sys.path.append('.')
from basicsr.archs import build_network
from basicsr.utils.options import parse_options

def load_model(config_path, checkpoint_path):
    """Load trained DiffMSR model"""
    opt, _ = parse_options('.', is_train=False)

    # Load from config
    model = build_network(opt['network_g'])
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['params_ema'])
    model.eval()
    model.cuda()

    return model

def preprocess_lq_slice(lq_slice, target_size=64):
    """Preprocess LQ slice to model input format"""
    # Normalize
    lq_slice = (lq_slice - lq_slice.min()) / (lq_slice.max() - lq_slice.min() + 1e-8)

    # Resize to target
    zoom_factors = (target_size / lq_slice.shape[0], target_size / lq_slice.shape[1])
    lq_resized = zoom(lq_slice, zoom_factors, order=3)

    # Convert to complex format (2 channel: real, imag)
    lq_complex = lq_resized.astype(np.complex128)
    lq_real = lq_complex.real[np.newaxis, :, :]
    lq_imag = lq_complex.imag[np.newaxis, :, :]
    lq_tensor = np.concatenate([lq_real, lq_imag], axis=0)

    return torch.from_numpy(lq_tensor).float().unsqueeze(0).cuda()

def postprocess_output(output, target_shape=(179, 221)):
    """Convert model output back to original size"""
    # Extract from tensor
    if isinstance(output, torch.Tensor):
        output = output.cpu().detach().numpy()

    # Assume output shape: (1, 2, H, W) with (real, imag) channels
    output = output.squeeze(0)  # (2, H, W)

    # Combine real and imag to get magnitude
    real = output[0]
    imag = output[1]
    magnitude = np.sqrt(real**2 + imag**2)

    # Resize to target shape
    zoom_factors = (target_shape[0] / magnitude.shape[0],
                    target_shape[1] / magnitude.shape[1])
    resized = zoom(magnitude, zoom_factors, order=3)

    return resized

def predict_volume(model, lq_nifti_path, lq_size=64, output_shape=(179, 221, 200)):
    """
    Predict full high-field volume from low-field input

    Returns:
        Predicted volume with shape (179, 221, 200)
    """
    # Load LQ volume
    lq_volume = load_nifti(lq_nifti_path)  # (112, 138, 40)

    # Interpolate to 200 slices
    zoom_factors = (1.0, 1.0, 200 / lq_volume.shape[2])
    lq_volume_200 = zoom(lq_volume, zoom_factors, order=3)

    # Predict each slice
    predicted_volume = np.zeros(output_shape, dtype=np.float32)

    with torch.no_grad():
        for slice_idx in range(200):
            lq_slice = lq_volume_200[:, :, slice_idx]

            # Preprocess
            lq_input = preprocess_lq_slice(lq_slice, lq_size)

            # Inference
            output = model(lq_input)

            # Postprocess
            pred_slice = postprocess_output(output, (179, 221))
            predicted_volume[:, :, slice_idx] = pred_slice

    return predicted_volume

def main():
    # Paths
    config_path = 'options/test.yml'
    checkpoint_path = 'experiments/kaggle_mri_S2_x4/models/net_g_latest.pth'
    test_data_dir = 'path/to/kaggle/test/low_field'
    output_csv = 'submission.csv'

    # Load model
    print("Loading model...")
    model = load_model(config_path, checkpoint_path)

    # Get test files
    test_files = sorted(Path(test_data_dir).glob('*.nii.gz'))
    print(f"Found {len(test_files)} test samples")

    # Predict all samples
    predictions = {}

    for test_file in test_files:
        sample_id = test_file.stem.replace('_lowfield', '').replace('.nii', '')
        print(f"Predicting {sample_id}...")

        pred_volume = predict_volume(model, test_file)
        predictions[sample_id] = pred_volume

    # Create submission
    print("Creating submission CSV...")
    submission_df = create_submission_df(predictions)
    submission_df.to_csv(output_csv, index=False)

    print(f"✓ Submission saved to {output_csv}")
    print(f"  Total rows: {len(submission_df)}")

if __name__ == '__main__':
    main()
```

## Important Considerations

### 1. Magnitude-Only Data Limitation

The Kaggle dataset is magnitude-only (real-valued), while DiffMSR expects complex k-space data. The preprocessing creates "fake" complex data with zero imaginary components. This means:

- ✓ The spatial SR network will work fine
- ⚠️ The k-space data consistency (DC) layer may be less effective
- ⚠️ You might want to reduce DC layer weight or disable it

To disable DC layer, modify `DiffMSR_Main/models/DiffMSR_S1_model.py` line ~100-120 (comment out DC layer application).

### 2. Single-Contrast Limitation

The model expects T1 and T2 contrasts, but you only have T1. The preprocessing duplicates T1 for both. This reduces the benefit of multi-contrast learning but should still work.

### 3. Resolution Adaptation

Original: 64×64 → 256×256 (clean 4× upscaling)
Your data: 112×138 → 179×221 (irregular ~1.6× upscaling)

The preprocessing rescales to standard DiffMSR sizes, then rescales back during inference. Some detail loss is expected.

### 4. Alternative: Modify Model for Native Resolution

For better results, you could modify the model to work with native resolutions:

```yaml
# In config
gt_size: 221  # Closest power-friendly size
network_g:
  # Keep architecture but adjust to handle 221×179 inputs
```

This requires changes to:
- Window sizes in transformer layers
- Upsampling layers to match your exact scale factor

## Expected Results

With ~3000 training slices:
- **Stage 1 (S1)**: Should achieve decent SR quality
- **Stage 2 (S2)**: May provide marginal improvement (diffusion helps more with complex data)

**Recommendation**: Focus on Stage 1 training first. Only proceed to Stage 2 if S1 results are satisfactory.

## Troubleshooting

**Issue**: Out of memory during training
- **Solution**: Reduce `batch_size_per_gpu` in config (try 2 or 1)

**Issue**: Training too slow
- **Solution**: Reduce `total_iter` to 250K or increase `batch_size_per_gpu`

**Issue**: Poor results on validation
- **Solution**: Check if preprocessing normalized data correctly. Try different augmentation settings.

**Issue**: DC layer errors
- **Solution**: The DC layer expects complex data. With magnitude-only, you may need to disable it (see consideration #1 above).
