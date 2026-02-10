# Kaggle MRI Inference & Submission Guide

Complete workflow for running inference on test data and creating Kaggle submission.

## Overview

**Input:** Low-field .nii test volumes (112 x 138 x 40 slices)
**Output:** Kaggle submission CSV with base64-encoded high-field predictions (179 x 221 pixels)

## Pipeline Steps

```
Test .nii files
    |
    v
[1. Preprocess] -> .mat files (64x64 LQ slices)
    |
    v
[2. Run Inference] -> .png files (256x256 SR slices)
    |
    v
[3. Create Submission] -> submission.csv (179x221 base64-encoded)
    |
    v
Upload to Kaggle
```

---

## Step 1: Preprocess Test Data

### Structure Test Data

Place your Kaggle test data in the project:

```
test/
├── low_field/
│   ├── sample_019_lowfield.nii.gz
│   ├── sample_020_lowfield.nii.gz
│   └── ...
└── high_field/  (optional - only if you have ground truth)
    ├── sample_019_highfield.nii.gz
    └── ...
```

### Run Preprocessing

```bash
python preprocess_kaggle_to_diffmsr.py \
    --input ./test \
    --output mri_data_complex/mc_brain_test \
    --train-split 1.0 \
    --seed 42
```

**Note:** `--train-split 1.0` puts all data in the "train" folder (the naming doesn't matter for inference).

### Expected Output

```
mri_data_complex/mc_brain_test/
└── train/
    ├── sample_019_slice_000.mat
    ├── sample_019_slice_001.mat
    ├── ...
    └── sample_019_slice_199.mat  (200 slices per sample)
```

---

## Step 2: Update Test Configuration

Update `options/test_kaggle.yml` (see configuration file) to:
- Point to trained Stage 2 model weights
- Point to test data directory
- Set correct output paths

---

## Step 3: Run Inference

### Using Stage 2 Model (Recommended)

```bash
CUDA_VISIBLE_DEVICES=0 python DiffMSR_Main/test.py -opt options/test_kaggle.yml
```

### Expected Runtime

- **GPU:** ~1-2 seconds per slice
- **200 slices per sample:** ~5-10 minutes per sample
- **For N test samples:** ~(5-10) x N minutes

### Output Location

```
experiments/kaggle_mri_S2_x4_test/visualization/Brain_test/
├── sample_019_slice_000.png  (256x256 grayscale images)
├── sample_019_slice_001.png
├── ...
└── sample_XXX_slice_199.png
```

---

## Step 4: Create Kaggle Submission

### Run Submission Creator

```bash
python create_kaggle_submission.py \
    --input experiments/kaggle_mri_S2_x4_test/visualization/Brain_test \
    --output submission.csv \
    --verify
```

### What This Does

1. **Loads** all 256x256 PNG outputs from model
2. **Resizes** back to 179x221 (original high-field resolution)
3. **Base64 encodes** each slice as PNG
4. **Creates CSV** with columns:
   - `row_id`: e.g., "sample_019_slice_050"
   - `prediction`: base64-encoded string
5. **Verifies** completeness (200 slices per sample)

### Expected Output

```
submission.csv created successfully!
Total rows: 2000 (for 10 test samples)
Unique samples: 10
```

### CSV Format

```csv
row_id,prediction
sample_019_slice_000,iVBORw0KGgoAAAANSUhEUgAA...
sample_019_slice_001,iVBORw0KGgoAAAANSUhEUgAA...
...
```

---

## Step 5: Upload to Kaggle

1. Go to [Kaggle Competition Submission Page](https://www.kaggle.com/competitions/mri-super-resolution-challenge-cs-gy-9223/submit)
2. Upload `submission.csv`
3. Wait for evaluation

---

## Complete Command Summary

```bash
# 1. Preprocess test data
python preprocess_kaggle_to_diffmsr.py \
    --input ./test \
    --output mri_data_complex/mc_brain_test \
    --train-split 1.0

# 2. Run inference
CUDA_VISIBLE_DEVICES=0 python DiffMSR_Main/test.py -opt options/test_kaggle.yml

# 3. Create submission
python create_kaggle_submission.py \
    --input experiments/kaggle_mri_S2_x4_test/visualization/Brain_test \
    --output submission.csv \
    --verify

# 4. Upload submission.csv to Kaggle
```

---

## Troubleshooting

### Error: "No PNG files found"

**Cause:** Inference didn't run successfully or output path is wrong.

**Solution:**
- Check inference logs in `experiments/kaggle_mri_S2_x4_test/log/`
- Verify model weights exist at the path specified in test_kaggle.yml
- Check GPU memory (inference requires ~8-10GB for 256x256 images)

### Error: "Cannot parse filename"

**Cause:** PNG filenames don't match expected pattern.

**Solution:**
- Ensure test data preprocessing used same naming convention
- Check PNG files in visualization folder
- Modify `parse_filename()` function if needed

### Warning: "Missing slices"

**Cause:** Some slices failed during inference.

**Solution:**
- Check inference logs for errors
- Verify preprocessed .mat files are complete
- Re-run inference on failed samples

### Submission has wrong number of rows

**Expected:** 200 rows per test sample

**Solution:**
- Run with `--verify` flag to see which samples are incomplete
- Check that all 200 slices were preprocessed correctly
- Re-run inference if needed

---

## Advanced Options

### Using Stage 1 Model Only

If Stage 2 training isn't complete, you can test with Stage 1:

```bash
# Update test config to use Stage 1 model
# Change model_type to DiffMSRS1Model
# Update pretrain_network_g path

CUDA_VISIBLE_DEVICES=0 python DiffMSR_Main/test.py -opt options/test_kaggle_s1.yml
```

### Batch Processing Test Samples

For large test sets, process in batches:

```bash
# Process samples 1-10
python create_kaggle_submission.py \
    --input experiments/kaggle_mri_S2_x4_test/visualization/Brain_test \
    --output submission_batch1.csv

# Combine CSVs later
import pandas as pd
df1 = pd.read_csv('submission_batch1.csv')
df2 = pd.read_csv('submission_batch2.csv')
combined = pd.concat([df1, df2]).sort_values('row_id')
combined.to_csv('submission_final.csv', index=False)
```

### Verify Submission Before Upload

```python
import pandas as pd
import base64
from PIL import Image
import io

# Load submission
df = pd.read_csv('submission.csv')

# Check first prediction
encoded = df['prediction'].iloc[0]
decoded = base64.b64decode(encoded)
img = Image.open(io.BytesIO(decoded))

print(f"Image size: {img.size}")  # Should be (221, 179)
print(f"Mode: {img.mode}")        # Should be 'L' (grayscale)

# Display
img.show()
```

---

## Performance Tips

### Speed Up Inference

1. **Increase batch size** (if GPU memory allows):
   - Edit test_kaggle.yml: `batch_size_per_gpu: 2` or `4`

2. **Reduce diffusion timesteps** (slight quality tradeoff):
   - Edit test_kaggle.yml: `timesteps: 2` (default is 4 for inference)

3. **Use mixed precision** (requires code modification):
   - Add to test.py: `torch.cuda.amp.autocast()`

### Reduce Memory Usage

1. **Process fewer slices at once**:
   - Keep `batch_size_per_gpu: 1`

2. **Clear cache between samples**:
   - Already done in validation code: `torch.cuda.empty_cache()`

---

## Quality Checks

Before submitting, verify a few predictions visually:

```bash
# Extract and view a prediction
python -c "
import pandas as pd
import base64
from PIL import Image
import io

df = pd.read_csv('submission.csv')
row = df.iloc[100]  # Check slice 100

decoded = base64.b64decode(row['prediction'])
img = Image.open(io.BytesIO(decoded))
img.save('check_slice_100.png')
print(f'Saved check_slice_100.png ({img.size})')
"
```

Compare with:
- Ground truth (if available)
- Low-field input (visually should be sharper)
- Training validation results

---

## Next Steps After Submission

1. **Check Leaderboard Score**
   - PSNR and SSIM metrics
   - Compare with baseline

2. **Iterate if Needed**
   - Continue training if score is low
   - Try different hyperparameters
   - Experiment with test-time augmentation

3. **Ensemble Multiple Models**
   - Train with different seeds
   - Average predictions before submission
