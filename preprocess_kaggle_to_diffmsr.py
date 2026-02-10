"""
Preprocess Kaggle MRI Super-Resolution Challenge data for DiffMSR training

This script:
1. Loads paired low-field (64mT) and high-field (3T) NIfTI volumes
2. Extracts all 200 slices from high-field volumes
3. Interpolates corresponding slices from low-field volumes (40 -> 200 slices)
4. Converts to .mat format expected by DiffMSR
5. Handles train/validation splitting

Dataset info:
  Low-field:  112 x 138 x 40  (1.6 x 1.6 x 5.0 mm)
  High-field: 179 x 221 x 200 (1.0 x 1.0 x 1.0 mm)
"""

import numpy as np
import nibabel as nib
import scipy.io as sio
from pathlib import Path
from scipy.ndimage import zoom
import pandas as pd
import argparse
from tqdm import tqdm

# Import from the provided extract_slices.py
from extract_slices import load_nifti


def interpolate_lq_volume_to_200_slices(lq_volume):
    """
    Interpolate low-field volume from 40 slices to 200 slices to match high-field.

    Args:
        lq_volume: numpy array of shape (112, 138, 40)

    Returns:
        Interpolated volume of shape (112, 138, 200)
    """
    # Interpolate along z-axis (slice dimension)
    zoom_factors = (1.0, 1.0, 200 / lq_volume.shape[2])
    interpolated = zoom(lq_volume, zoom_factors, order=3)  # bicubic interpolation
    return interpolated


def resize_slice(slice_2d, target_size):
    """
    Resize 2D slice to target size using bicubic interpolation.

    Args:
        slice_2d: 2D numpy array
        target_size: Tuple (height, width) or single int for square

    Returns:
        Resized 2D numpy array
    """
    if isinstance(target_size, int):
        target_size = (target_size, target_size)

    if slice_2d.shape == target_size:
        return slice_2d

    zoom_factors = (target_size[0] / slice_2d.shape[0],
                    target_size[1] / slice_2d.shape[1])
    return zoom(slice_2d, zoom_factors, order=3)


def normalize_slice(slice_2d):
    """Normalize slice to [0, 1] range."""
    slice_min = slice_2d.min()
    slice_max = slice_2d.max()

    if slice_max - slice_min < 1e-8:
        return slice_2d * 0

    return (slice_2d - slice_min) / (slice_max - slice_min)


def process_volume_pair(lq_path, gt_path, output_dir, sample_name,
                        gt_size=256, lq_size=64, start_slice=0, end_slice=None):
    """
    Process a paired low-field/high-field volume.

    Args:
        lq_path: Path to low-field NIfTI (112x138x40)
        gt_path: Path to high-field NIfTI (179x221x200)
        output_dir: Output directory for .mat files
        sample_name: Sample identifier (e.g., "sample_001")
        gt_size: Target GT size (default 256 for DiffMSR)
        lq_size: Target LQ size (default 64 for 4x SR)
        start_slice: First slice index to process (default 0)
        end_slice: Last slice index to process (default None = all 200)

    Returns:
        Number of slices processed
    """
    # Load volumes
    print(f"  Loading {lq_path.name}...")
    lq_volume = load_nifti(lq_path)  # Shape: (112, 138, 40)

    print(f"  Loading {gt_path.name}...")
    gt_volume = load_nifti(gt_path)  # Shape: (179, 221, 200)

    print(f"  LQ shape: {lq_volume.shape}, GT shape: {gt_volume.shape}")

    # Interpolate LQ volume from 40 to 200 slices
    print(f"  Interpolating LQ from {lq_volume.shape[2]} to 200 slices...")
    lq_volume_200 = interpolate_lq_volume_to_200_slices(lq_volume)
    print(f"  Interpolated LQ shape: {lq_volume_200.shape}")

    # Determine slice range
    num_slices = gt_volume.shape[2]
    if end_slice is None:
        end_slice = num_slices

    slice_count = 0
    output_path = Path(output_dir)

    # Process each slice
    for slice_idx in tqdm(range(start_slice, end_slice), desc=f"  Processing {sample_name}"):
        # Extract 2D slices
        gt_slice = gt_volume[:, :, slice_idx]  # (179, 221)
        lq_slice = lq_volume_200[:, :, slice_idx]  # (112, 138)

        # Normalize
        gt_slice = normalize_slice(gt_slice)
        lq_slice = normalize_slice(lq_slice)

        # Resize to target sizes
        gt_resized = resize_slice(gt_slice, (gt_size, gt_size))  # (256, 256)
        lq_resized = resize_slice(lq_slice, (lq_size, lq_size))  # (64, 64)

        # Also create 128x128 intermediate resolution
        gt_128 = resize_slice(gt_slice, (128, 128))
        lq_128 = resize_slice(lq_slice, (128, 128))

        # Convert to complex-valued format (magnitude only, zero phase)
        # DiffMSR expects complex data
        gt_complex = gt_resized.astype(np.complex128)
        lq_complex = lq_resized.astype(np.complex128)
        gt_128_complex = gt_128.astype(np.complex128)
        lq_128_complex = lq_128.astype(np.complex128)

        # Create .mat dictionary
        # Both T1 and T2 use the same T1-weighted data (single-contrast dataset)
        mat_dict = {
            'T2': gt_complex,           # GT high-field (256x256)
            'T2_64': lq_complex,        # LQ low-field (64x64)
            'T2_128': gt_128_complex,   # Intermediate (128x128)
            'T1': gt_complex,           # Reference (same as GT for single-contrast)
            'T1_64': lq_complex,        # Reference LQ
            'T1_128': lq_128_complex,   # Reference intermediate
        }

        # Save to .mat file
        output_file = output_path / f"{sample_name}_slice_{slice_idx:03d}.mat"
        sio.savemat(output_file, mat_dict)
        slice_count += 1

    return slice_count


def process_kaggle_dataset(data_dir, output_dir, train_csv_path=None,
                           gt_size=256, lq_size=64,
                           train_val_split=0.9, random_seed=42):
    """
    Process entire Kaggle MRI dataset.

    Args:
        data_dir: Root directory with train/ subdirectory
        output_dir: Base output directory (will create train/ and valid/ subdirs)
        train_csv_path: Optional path to train.csv for metadata
        gt_size: Target GT size
        lq_size: Target LQ size
        train_val_split: Fraction for training (default 0.9 = 90% train, 10% val)
        random_seed: Random seed for reproducible splitting
    """
    data_path = Path(data_dir)

    # Expected structure: data_dir/train/low_field/ and data_dir/train/high_field/
    lq_dir = data_path / 'train' / 'low_field'
    gt_dir = data_path / 'train' / 'high_field'

    if not lq_dir.exists() or not gt_dir.exists():
        print(f"Error: Expected structure:")
        print(f"  {data_dir}/train/low_field/")
        print(f"  {data_dir}/train/high_field/")
        return

    # Get sorted list of NIfTI files
    lq_files = sorted(list(lq_dir.glob('*.nii*')))
    gt_files = sorted(list(gt_dir.glob('*.nii*')))

    print(f"\nFound {len(lq_files)} low-field and {len(gt_files)} high-field volumes")

    if len(lq_files) != len(gt_files):
        print("Warning: Mismatch in number of LQ and GT files!")
        return

    # Load train.csv if available for additional metadata
    if train_csv_path and Path(train_csv_path).exists():
        train_df = pd.read_csv(train_csv_path)
        print(f"Loaded train.csv with {len(train_df)} entries")

    # Split samples into train/val
    np.random.seed(random_seed)
    num_samples = len(lq_files)
    indices = np.arange(num_samples)
    np.random.shuffle(indices)

    split_idx = int(num_samples * train_val_split)
    train_indices = set(indices[:split_idx])
    val_indices = set(indices[split_idx:])

    print(f"\nSplit: {len(train_indices)} train samples, {len(val_indices)} val samples")

    # Create output directories
    train_output = Path(output_dir) / 'train'
    val_output = Path(output_dir) / 'valid'
    train_output.mkdir(parents=True, exist_ok=True)
    val_output.mkdir(parents=True, exist_ok=True)

    # Process each paired volume
    total_train_slices = 0
    total_val_slices = 0

    for idx, (lq_file, gt_file) in enumerate(zip(lq_files, gt_files)):
        # Extract sample name (e.g., "sample_001")
        # Assuming filenames like: sample_001_lowfield.nii.gz
        sample_name = lq_file.stem.replace('_lowfield', '').replace('.nii', '')

        print(f"\n[{idx+1}/{num_samples}] Processing {sample_name}")

        # Determine if this goes to train or val
        if idx in train_indices:
            output_subdir = train_output
            split_name = "train"
        else:
            output_subdir = val_output
            split_name = "val"

        # Process all 200 slices
        num_slices = process_volume_pair(
            lq_file, gt_file, output_subdir, sample_name,
            gt_size, lq_size
        )

        if idx in train_indices:
            total_train_slices += num_slices
        else:
            total_val_slices += num_slices

        print(f"  -> {num_slices} slices saved to {split_name}/")

    print("\n" + "="*70)
    print("Processing complete!")
    print("="*70)
    print(f"Training slices:   {total_train_slices} (.mat files in {train_output})")
    print(f"Validation slices: {total_val_slices} (.mat files in {val_output})")
    print(f"\nNext steps:")
    print(f"1. Verify data: ls {train_output} | head")
    print(f"2. Update config YAML files to point to:")
    print(f"   dataroot_gt: {train_output}")
    print(f"   dataroot_lq: {train_output}")
    print(f"3. Update mask path: complex_data_demo/dc_mask/lr_4x.mat")
    print(f"4. Start training with: python DiffMSR_Main/train.py -opt options/train_DiffMSR_S1_x4.yml")


def main():
    parser = argparse.ArgumentParser(
        description='Preprocess Kaggle MRI Challenge data for DiffMSR',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all data with 90/10 train/val split
  python preprocess_kaggle_to_diffmsr.py \\
      --input /path/to/kaggle/data \\
      --output mri_data_complex/mc_brain

  # Custom sizes and split ratio
  python preprocess_kaggle_to_diffmsr.py \\
      --input /path/to/kaggle/data \\
      --output mri_data_complex/mc_brain \\
      --gt-size 256 \\
      --lq-size 64 \\
      --train-split 0.85
        """
    )

    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Path to Kaggle data directory (containing train/ subdirectory)'
    )
    parser.add_argument(
        '--output', '-o',
        required=True,
        help='Output directory (will create train/ and valid/ subdirs)'
    )
    parser.add_argument(
        '--train-csv',
        default=None,
        help='Optional path to train.csv for metadata'
    )
    parser.add_argument(
        '--gt-size',
        type=int,
        default=256,
        help='Target GT image size (default: 256)'
    )
    parser.add_argument(
        '--lq-size',
        type=int,
        default=64,
        help='Target LQ image size (default: 64 for 4x SR)'
    )
    parser.add_argument(
        '--train-split',
        type=float,
        default=0.9,
        help='Training split ratio (default: 0.9 = 90%% train, 10%% val)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for train/val split (default: 42)'
    )

    args = parser.parse_args()

    # Validate inputs
    if not 0 < args.train_split < 1:
        parser.error("--train-split must be between 0 and 1")

    if args.gt_size < args.lq_size:
        parser.error("--gt-size must be >= --lq-size")

    print("="*70)
    print("Kaggle MRI Super-Resolution -> DiffMSR Preprocessing")
    print("="*70)
    print(f"Input directory:  {args.input}")
    print(f"Output directory: {args.output}")
    print(f"GT size:          {args.gt_size}x{args.gt_size}")
    print(f"LQ size:          {args.lq_size}x{args.lq_size}")
    print(f"Train/val split:  {args.train_split*100:.0f}% / {(1-args.train_split)*100:.0f}%")
    print(f"Random seed:      {args.seed}")
    print("="*70)

    process_kaggle_dataset(
        args.input,
        args.output,
        args.train_csv,
        args.gt_size,
        args.lq_size,
        args.train_split,
        args.seed
    )


if __name__ == '__main__':
    main()
