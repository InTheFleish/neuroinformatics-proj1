# Preprocessing Kaggle MRI Data for DiffMSR

## Quick Start

```bash
# 1. Install dependencies
pip install nibabel scipy tqdm pandas

# 2. Run preprocessing
python preprocess_kaggle_to_diffmsr.py \
    --input /path/to/kaggle/data \
    --output mri_data_complex/mc_brain

# 3. Verify output
ls mri_data_complex/mc_brain/train/*.mat | wc -l
ls mri_data_complex/mc_brain/valid/*.mat | wc -l

# 4. Train
CUDA_VISIBLE_DEVICES=0 python DiffMSR_Main/train.py -opt options/train_DiffMSR_S1_x4.yml
```

## What the Preprocessing Does

The `preprocess_kaggle_to_diffmsr.py` script transforms Kaggle NIfTI data into DiffMSR-compatible .mat files:

### Input Format (Kaggle Dataset)
```
kaggle_data/
└── train/
    ├── low_field/
    │   ├── sample_001_lowfield.nii.gz   (112 × 138 × 40)
    │   ├── sample_002_lowfield.nii.gz
    │   └── ...
    └── high_field/
        ├── sample_001_highfield.nii.gz  (179 × 221 × 200)
        ├── sample_002_highfield.nii.gz
        └── ...
```

### Output Format (DiffMSR)
```
mri_data_complex/mc_brain/
├── train/
│   ├── sample_001_slice_000.mat
│   ├── sample_001_slice_001.mat
│   ├── ...
│   └── sample_015_slice_199.mat  (~3000 .mat files)
└── valid/
    ├── sample_016_slice_000.mat
    ├── ...
    └── sample_018_slice_199.mat  (~600 .mat files)
```

### Transformation Steps

1. **Volume Loading**: Reads paired NIfTI volumes using `nibabel`

2. **Slice Interpolation**:
   - Low-field has 40 slices, high-field has 200
   - Interpolates low-field to 200 slices using bicubic interpolation
   - Ensures slice-to-slice correspondence

3. **2D Slice Extraction**: Extracts all 200 axial slices from each volume
   - Slice format: `volume[:, :, slice_idx]`

4. **Normalization**: Normalizes each slice to [0, 1] range independently

5. **Resizing**:
   - Low-field: 112×138 → 64×64 (for 4× SR task)
   - High-field: 179×221 → 256×256 (standard DiffMSR size)
   - Creates intermediate 128×128 versions

6. **Complex Conversion**:
   - Converts real-valued magnitude to complex format
   - Sets imaginary component to 0 (simulates complex data)
   - Required for DiffMSR's k-space operations

7. **.mat File Creation**:
   ```python
   {
       'T2': gt_complex,        # 256×256 high-field GT
       'T2_64': lq_complex,     # 64×64 low-field LQ
       'T2_128': gt_128,        # 128×128 intermediate
       'T1': gt_complex,        # Reference (same as T2 for single-contrast)
       'T1_64': lq_complex,     # Reference LQ
       'T1_128': lq_128         # Reference intermediate
   }
   ```

8. **Train/Val Split**: Randomly splits samples (default 90/10)

## Command-Line Options

```bash
python preprocess_kaggle_to_diffmsr.py --help
```

| Option | Default | Description |
|--------|---------|-------------|
| `--input` | Required | Kaggle data directory (containing train/) |
| `--output` | Required | Output directory for .mat files |
| `--train-csv` | None | Optional train.csv for metadata |
| `--gt-size` | 256 | Target GT image size |
| `--lq-size` | 64 | Target LQ image size (for 4× SR) |
| `--train-split` | 0.9 | Training split ratio (0.9 = 90% train, 10% val) |
| `--seed` | 42 | Random seed for reproducible splitting |

## Examples

### Standard 4× Super-Resolution
```bash
python preprocess_kaggle_to_diffmsr.py \
    --input /data/kaggle_mri \
    --output mri_data_complex/mc_brain \
    --gt-size 256 \
    --lq-size 64
```

### 2× Super-Resolution
```bash
python preprocess_kaggle_to_diffmsr.py \
    --input /data/kaggle_mri \
    --output mri_data_complex/mc_brain_2x \
    --gt-size 256 \
    --lq-size 128
```

### Custom Train/Val Split (85/15)
```bash
python preprocess_kaggle_to_diffmsr.py \
    --input /data/kaggle_mri \
    --output mri_data_complex/mc_brain \
    --train-split 0.85 \
    --seed 123
```

## Expected Processing Time

- **18 samples × 200 slices = 3600 total slices**
- **~5-10 seconds per sample** (depends on I/O speed)
- **Total time: ~2-3 minutes**

## Verification

After preprocessing, verify the data:

```python
import scipy.io as sio
import numpy as np

# Load a sample file
data = sio.loadmat('mri_data_complex/mc_brain/train/sample_001_slice_100.mat')

# Check all required keys exist
required_keys = ['T1', 'T2', 'T1_64', 'T2_64', 'T1_128', 'T2_128']
for key in required_keys:
    assert key in data, f"Missing key: {key}"
    print(f"{key}: {data[key].shape}, dtype={data[key].dtype}")

# Verify shapes
assert data['T2'].shape == (256, 256), "GT shape mismatch"
assert data['T2_64'].shape == (64, 64), "LQ shape mismatch"
assert data['T2_128'].shape == (128, 128), "Mid shape mismatch"

# Verify complex type
assert data['T2'].dtype == np.complex128, "Should be complex128"

# Check value range (should be normalized)
print(f"Value range: [{np.abs(data['T2']).min():.3f}, {np.abs(data['T2']).max():.3f}]")

print("\n✓ All checks passed!")
```

## Troubleshooting

### Error: "Expected structure: .../train/low_field/"
**Cause**: Input directory doesn't match expected structure.

**Solution**: Ensure your Kaggle data is organized as:
```
<input_dir>/
└── train/
    ├── low_field/
    └── high_field/
```

### Error: "Warning: LQ slice X out of bounds"
**Cause**: Low-field volume has fewer than expected slices.

**Solution**: This is normal - the script will skip invalid slices. Check if volumes are corrupted.

### Warning: "Mismatch in number of LQ and GT files!"
**Cause**: Different number of files in low_field/ and high_field/.

**Solution**: Verify all paired samples exist. The script expects 1:1 correspondence.

### Output files are very large
**Cause**: .mat files store arrays uncompressed by default.

**Solution**: This is expected. Each .mat file is ~500KB-1MB. For 3600 files, expect ~2-4GB total.

### Values look wrong when inspecting .mat files
**Cause**: Complex numbers may display strangely.

**Solution**: Use `np.abs(data['T2'])` to view magnitude, or check `.real` and `.imag` separately.

## Next Steps

After preprocessing completes successfully:

1. **Update config files** (`options/train_DiffMSR_S1_x4.yml`):
   - Set `dataroot_gt: mri_data_complex/mc_brain/train`
   - Set `dataroot_lq: mri_data_complex/mc_brain/train`

2. **Start training**:
   ```bash
   CUDA_VISIBLE_DEVICES=0 python DiffMSR_Main/train.py -opt options/train_DiffMSR_S1_x4.yml
   ```

3. **Monitor progress**:
   ```bash
   tail -f experiments/<experiment_name>/log/train_*.log
   tensorboard --logdir experiments/<experiment_name>/tb_logger
   ```

4. See **KAGGLE_DATASET_GUIDE.md** for complete training and inference workflow.
