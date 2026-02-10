# Training Configuration Summary

Your Kaggle MRI dataset is preprocessed and configs are ready for training!

## ✅ Data Preprocessing Complete

```
mri_data_complex/mc_brain/
├── train/       3,200 .mat files (16 samples × 200 slices)
└── valid/       400 .mat files (2 samples × 200 slices)
```

## ✅ Configuration Updates

### Stage 1: `options/train_DiffMSR_S1_x4.yml`

**Changed:**
- ✅ Experiment name: `kaggle_mri_S1_x4`
- ✅ Dataset paths: `mri_data_complex/mc_brain/train` & `valid`
- ✅ Mask path: `complex_data_demo/dc_mask/lr_4x.mat`
- ✅ **Total iterations: 500,000 → 250,000** (halved)
- ✅ **LR milestones: [250K, 400K, 450K, 475K] → [125K, 200K, 225K, 237.5K]** (halved)

**Training parameters:**
- Batch size: 1 per GPU
- Learning rate: 1e-5
- Dataset enlargement: 100x
- Validation: Every 5,000 iterations
- Checkpoints: Every 5,000 iterations

### Stage 2: `options/train_DiffMSR_S2_x4.yml`

**Changed:**
- ✅ Experiment name: `kaggle_mri_S2_x4`
- ✅ Dataset paths: `mri_data_complex/mc_brain/train` & `valid`
- ✅ Mask path: `complex_data_demo/dc_mask/lr_4x.mat`
- ✅ **Pretrained paths: `experiments/kaggle_mri_S1_x4/models/net_g_*.pth`**
- ✅ **Total iterations: 500,000 → 250,000** (halved)
- ✅ **LR milestones: [250K, 400K, 450K, 475K] → [125K, 200K, 225K, 237.5K]** (halved)
- ✅ **LR decay encoder: 30,000 → 15,000** (halved)
- ✅ **LR decay SR: 300,000 → 150,000** (halved)

**Training parameters:**
- Batch size: 1 per GPU
- Learning rate: 2e-4
- Diffusion timesteps: 8 (training)
- Knowledge distillation temperature: 0.15
- Validation: Every 5,000 iterations
- Checkpoints: Every 5,000 iterations

## 🚀 Training Commands

### Start Stage 1 Training
```bash
CUDA_VISIBLE_DEVICES=0 python DiffMSR_Main/train.py -opt options/train_DiffMSR_S1_x4.yml
```

**Expected duration:** ~1-1.5 days on RTX 3090 (halved from original 2-3 days)

**Monitor progress:**
```bash
# View training logs
tail -f experiments/kaggle_mri_S1_x4/log/train_kaggle_mri_S1_x4_*.log

# Start TensorBoard
tensorboard --logdir experiments/kaggle_mri_S1_x4/tb_logger
```

**Output location:**
```
experiments/kaggle_mri_S1_x4/
├── models/
│   ├── net_g_5000.pth
│   ├── net_g_10000.pth
│   └── ...
├── log/
├── visualization/
└── training_states/
```

### Start Stage 2 Training (After Stage 1 completes)

**Wait for Stage 1 to finish**, then:

```bash
CUDA_VISIBLE_DEVICES=0 python DiffMSR_Main/train.py -opt options/train_DiffMSR_S2_x4.yml
```

**Expected duration:** ~1-1.5 days on RTX 3090

**Output location:**
```
experiments/kaggle_mri_S2_x4/
├── models/
│   ├── net_g_5000.pth
│   ├── net_g_10000.pth
│   └── ...
├── log/
├── visualization/
└── training_states/
```

## 📊 Training Progress Checkpoints

With halved iterations, you'll have **50 checkpoints** total (every 5K iterations):

| Iteration | Checkpoint | Expected Time (S1) | Expected Time (S2) |
|-----------|------------|-------------------|-------------------|
| 5,000 | ✓ | ~30 min | ~30 min |
| 10,000 | ✓ | ~1 hour | ~1 hour |
| 50,000 | ✓ | ~5 hours | ~5 hours |
| 125,000 | ✓ LR drop | ~12 hours | ~12 hours |
| 200,000 | ✓ LR drop | ~20 hours | ~20 hours |
| 225,000 | ✓ LR drop | ~23 hours | ~23 hours |
| 237,500 | ✓ LR drop | ~24 hours | ~24 hours |
| 250,000 | ✓ Complete | ~25 hours | ~25 hours |

## 🔍 Validation Metrics

Both stages track:
- **PSNR** (Peak Signal-to-Noise Ratio)
- **SSIM** (Structural Similarity Index)

Validation runs every 5,000 iterations on the 400 validation slices.

## ⚡ Performance Tips

**If training is too slow:**
1. Reduce `dataset_enlarge_ratio` from 100 to 50 (in YAML)
2. Increase `batch_size_per_gpu` to 2 or 4 (if GPU memory allows)
3. Use mixed precision training (requires code modification)

**If running out of GPU memory:**
1. Keep `batch_size_per_gpu: 1`
2. Reduce `gt_size` from 256 to 192 (in YAML)
3. Reduce `num_worker_per_gpu` from 1 to 0

**To pause/resume training:**
- Training automatically saves checkpoint states
- To resume: Set `resume_state: experiments/kaggle_mri_S1_x4/training_states/XXXXX.state` in YAML
- Or enable `auto_resume: true` in YAML

## 📝 Notes

1. **Stage 2 dependency**: Stage 2 requires completed Stage 1 weights at:
   - `experiments/kaggle_mri_S1_x4/models/net_g_*.pth`
   - The `*` wildcard will match the latest checkpoint automatically

2. **Data consistency layer**: The model uses k-space DC layer which may be suboptimal for magnitude-only data. If results are poor, consider disabling it (see `KAGGLE_DATASET_GUIDE.md`).

3. **Single-contrast limitation**: The dataset uses T1-weighted data for both T1 and T2 (duplicated). This reduces multi-contrast learning benefits but should still work.

4. **Iteration reduction**: Halving iterations reduces training time but may affect final quality. Monitor validation metrics to decide if more training is needed.

## 🎯 Success Criteria

**Good training indicators:**
- ✅ Training loss steadily decreasing
- ✅ PSNR increasing over iterations
- ✅ SSIM increasing over iterations
- ✅ No NaN or Inf in losses

**Warning signs:**
- ⚠️ Loss not decreasing after 50K iterations
- ⚠️ Validation metrics not improving
- ⚠️ NaN/Inf values in logs

## 🆘 Troubleshooting

**Training crashes with CUDA OOM:**
- Reduce batch size to 1 (already set)
- Reduce gt_size to 192 or 128

**No improvement in metrics:**
- Check if data loaded correctly (view logs)
- Verify mask file exists and is loaded
- Consider increasing learning rate slightly

**Training too slow:**
- Check GPU utilization (`nvidia-smi`)
- Increase num_workers if CPU/RAM available
- Reduce dataset_enlarge_ratio

## Next Steps

1. **Start Stage 1 training now**
2. **Monitor progress** via logs and TensorBoard
3. **Wait for completion** (~25 hours)
4. **Start Stage 2** with the trained S1 weights
5. **Evaluate final model** on test set

For detailed guidance on inference and submission creation, see **`KAGGLE_DATASET_GUIDE.md`**.
