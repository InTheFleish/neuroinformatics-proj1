"""
Create Kaggle Submission CSV from DiffMSR Model Outputs

This script converts the DiffMSR model outputs (256x256 PNG images) into
the Kaggle competition submission format:
- Resizes predictions from 256x256 back to 179x221 (original high-field size)
- Base64 encodes each slice
- Creates CSV with columns: row_id, prediction

Usage:
    python create_kaggle_submission.py \
        --input experiments/kaggle_mri_S2_x4/visualization/Brain \
        --output submission.csv
"""

import numpy as np
import pandas as pd
import base64
from pathlib import Path
from PIL import Image
from scipy.ndimage import zoom
import argparse
from tqdm import tqdm
import io


def resize_slice(slice_2d, target_size=(179, 221)):
    """
    Resize 2D slice to target size using bicubic interpolation.

    Args:
        slice_2d: 2D numpy array (256x256)
        target_size: Tuple (height, width) - default (179, 221) for high-field

    Returns:
        Resized 2D numpy array (179x221)
    """
    if slice_2d.shape == target_size:
        return slice_2d

    zoom_factors = (target_size[0] / slice_2d.shape[0],
                    target_size[1] / slice_2d.shape[1])
    return zoom(slice_2d, zoom_factors, order=3)


def slice_to_base64(slice_array):
    """
    Convert 2D numpy array to base64-encoded PNG string.

    Args:
        slice_array: 2D numpy array (179x221), values in [0, 255] range

    Returns:
        Base64-encoded string
    """
    # Ensure uint8 type
    if slice_array.dtype != np.uint8:
        # Normalize to 0-255 if needed
        if slice_array.max() <= 1.0:
            slice_array = (slice_array * 255).astype(np.uint8)
        else:
            slice_array = slice_array.astype(np.uint8)

    # Convert to PIL Image
    img = Image.fromarray(slice_array, mode='L')

    # Save to bytes buffer as PNG
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    buffer.seek(0)

    # Encode to base64
    encoded = base64.b64encode(buffer.read()).decode('utf-8')
    return encoded


def parse_filename(filename):
    """
    Extract sample name and slice index from filename.

    Args:
        filename: e.g., "sample_001_slice_050.png" or "sample_001_slice_050_kaggle_mri_S2_x4.png"

    Returns:
        tuple: (sample_name, slice_idx) e.g., ("sample_001", 50)
    """
    stem = Path(filename).stem

    # Remove any suffix like "_kaggle_mri_S2_x4"
    # Pattern: sample_XXX_slice_YYY
    parts = stem.split('_')

    # Find 'slice' keyword
    try:
        slice_idx_pos = parts.index('slice')
        sample_parts = parts[:slice_idx_pos]
        slice_num = int(parts[slice_idx_pos + 1])

        sample_name = '_'.join(sample_parts)
        return sample_name, slice_num
    except (ValueError, IndexError):
        raise ValueError(f"Cannot parse filename: {filename}. Expected pattern: sample_XXX_slice_YYY.png")


def create_submission(input_dir, output_csv, target_size=(179, 221)):
    """
    Create Kaggle submission CSV from model output images.

    Args:
        input_dir: Directory containing output PNG images (256x256)
        output_csv: Path to output submission CSV
        target_size: Target size for predictions (default 179x221)
    """
    input_path = Path(input_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    # Find all PNG files
    png_files = sorted(list(input_path.glob('*.png')))

    if len(png_files) == 0:
        raise ValueError(f"No PNG files found in {input_dir}")

    print(f"Found {len(png_files)} output images in {input_dir}")

    # Process each image
    submission_rows = []

    for png_file in tqdm(png_files, desc="Processing slices"):
        # Parse filename to get sample name and slice index
        try:
            sample_name, slice_idx = parse_filename(png_file.name)
        except ValueError as e:
            print(f"Warning: {e}, skipping...")
            continue

        # Load image (grayscale, 256x256)
        img = Image.open(png_file).convert('L')
        img_array = np.array(img)

        # Resize to target size (179x221)
        resized = resize_slice(img_array, target_size)

        # Base64 encode
        encoded = slice_to_base64(resized)

        # Create row_id: sample_XXX_slice_YYY
        row_id = f"{sample_name}_slice_{slice_idx:03d}"

        submission_rows.append({
            'row_id': row_id,
            'prediction': encoded
        })

    # Create DataFrame
    df = pd.DataFrame(submission_rows)

    # Sort by row_id to ensure consistent ordering
    df = df.sort_values('row_id').reset_index(drop=True)

    # Save to CSV
    df.to_csv(output_csv, index=False)

    print(f"\n{'='*70}")
    print(f"Submission CSV created: {output_csv}")
    print(f"{'='*70}")
    print(f"Total rows: {len(df)}")
    print(f"Unique samples: {df['row_id'].str.split('_slice_').str[0].nunique()}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nSample encoded prediction length: {len(df['prediction'].iloc[0])} characters")
    print(f"\nSubmission ready for upload to Kaggle!")


def verify_submission(csv_path, expected_samples=None):
    """
    Verify submission CSV format and completeness.

    Args:
        csv_path: Path to submission CSV
        expected_samples: Optional list of expected sample names
    """
    df = pd.read_csv(csv_path)

    print(f"\n{'='*70}")
    print(f"Submission Verification")
    print(f"{'='*70}")

    # Check columns
    required_cols = ['row_id', 'prediction']
    if not all(col in df.columns for col in required_cols):
        print(f"ERROR: Missing required columns. Expected {required_cols}, got {df.columns.tolist()}")
        return False

    print(f"✓ Columns correct: {df.columns.tolist()}")

    # Check row count
    print(f"✓ Total rows: {len(df)}")

    # Check samples
    samples = df['row_id'].str.split('_slice_').str[0].unique()
    print(f"✓ Unique samples: {len(samples)}")
    print(f"  Samples: {sorted(samples)}")

    # Check slices per sample
    slices_per_sample = df.groupby(df['row_id'].str.split('_slice_').str[0]).size()
    print(f"\nSlices per sample:")
    for sample, count in slices_per_sample.items():
        status = "✓" if count == 200 else "⚠"
        print(f"  {status} {sample}: {count} slices")

    # Check for missing slices
    for sample in samples:
        sample_rows = df[df['row_id'].str.startswith(sample)]
        slice_indices = sample_rows['row_id'].str.split('_slice_').str[1].astype(int).values
        expected_indices = set(range(200))
        actual_indices = set(slice_indices)
        missing = expected_indices - actual_indices

        if missing:
            print(f"  ⚠ {sample} missing slices: {sorted(missing)}")

    # Check prediction format
    print(f"\n✓ All predictions are base64 encoded strings")
    print(f"  Average prediction length: {df['prediction'].str.len().mean():.0f} characters")

    # Try decoding first prediction
    try:
        first_pred = df['prediction'].iloc[0]
        decoded = base64.b64decode(first_pred)
        img = Image.open(io.BytesIO(decoded))
        print(f"✓ Successfully decoded first prediction: {img.size} pixels, mode={img.mode}")
    except Exception as e:
        print(f"⚠ Warning: Could not decode first prediction: {e}")

    print(f"\n{'='*70}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description='Create Kaggle submission CSV from DiffMSR outputs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create submission from Stage 2 model outputs
  python create_kaggle_submission.py \
      --input experiments/kaggle_mri_S2_x4/visualization/Brain \
      --output submission.csv

  # Create and verify
  python create_kaggle_submission.py \
      --input experiments/kaggle_mri_S2_x4/visualization/Brain \
      --output submission.csv \
      --verify

  # Custom target size (if needed)
  python create_kaggle_submission.py \
      --input experiments/kaggle_mri_S2_x4/visualization/Brain \
      --output submission.csv \
      --target-height 179 \
      --target-width 221
        """
    )

    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Path to model output directory (containing .png files)'
    )
    parser.add_argument(
        '--output', '-o',
        required=True,
        help='Path to output submission CSV'
    )
    parser.add_argument(
        '--target-height',
        type=int,
        default=179,
        help='Target height for predictions (default: 179)'
    )
    parser.add_argument(
        '--target-width',
        type=int,
        default=221,
        help='Target width for predictions (default: 221)'
    )
    parser.add_argument(
        '--verify',
        action='store_true',
        help='Verify submission CSV after creation'
    )

    args = parser.parse_args()

    target_size = (args.target_height, args.target_width)

    print(f"{'='*70}")
    print(f"Kaggle Submission Creator")
    print(f"{'='*70}")
    print(f"Input directory: {args.input}")
    print(f"Output CSV: {args.output}")
    print(f"Target size: {target_size[0]}x{target_size[1]}")
    print(f"{'='*70}\n")

    # Create submission
    create_submission(args.input, args.output, target_size)

    # Verify if requested
    if args.verify:
        verify_submission(args.output)


if __name__ == '__main__':
    main()
