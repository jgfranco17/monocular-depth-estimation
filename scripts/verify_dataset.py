"""Verify NYU Depth V2 dataset integrity before preprocessing.

This script checks:
1. File existence
2. File size (~2.8 GB expected)
3. MD5 checksum (optional, can be slow)
"""

import hashlib
import sys
from pathlib import Path


def compute_md5(file_path: Path, chunk_size: int = 8192) -> str:
    """Compute MD5 hash of a file.

    Args:
        file_path: Path to file
        chunk_size: Size of chunks to read (default 8KB)

    Returns:
        MD5 hash as hexadecimal string
    """
    md5_hash = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            md5_hash.update(chunk)
    return md5_hash.hexdigest()


def verify_dataset(check_md5: bool = False) -> bool:
    """Verify NYU Depth V2 dataset file.

    Args:
        check_md5: Whether to verify MD5 checksum (slow)

    Returns:
        True if all checks pass, False otherwise
    """
    # Expected values
    expected_path = Path("data/nyu_depth_v2/raw/nyu_depth_v2_labeled.mat")
    expected_size_min = 2.5 * 1024**3  # 2.5 GB
    expected_size_max = 3.0 * 1024**3  # 3.0 GB
    expected_md5 = "694a35c3ba45f6a8bcbb1cab809ea94b"

    print("NYU Depth V2 Dataset Verification")
    print("=" * 50)

    # Check 1: File existence
    print(f"\n[1/3] Checking file existence...")
    if not expected_path.exists():
        print(f"✗ File not found: {expected_path}")
        print(f"\nPlease download nyu_depth_v2_labeled.mat and place it at:")
        print(f"  {expected_path.absolute()}")
        print(f"\nDownload from:")
        print(f"  http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat")
        return False
    print(f"✓ File exists: {expected_path}")

    # Check 2: File size
    print(f"\n[2/3] Checking file size...")
    file_size = expected_path.stat().st_size
    file_size_gb = file_size / 1024**3

    if file_size < expected_size_min or file_size > expected_size_max:
        print(f"✗ File size unexpected: {file_size_gb:.2f} GB")
        print(
            f"  Expected: ~2.8 GB ({expected_size_min / 1024**3:.1f} - {expected_size_max / 1024**3:.1f} GB)"
        )
        print(f"  The file may be corrupted or incomplete.")
        return False
    print(f"✓ File size: {file_size_gb:.2f} GB (within expected range)")

    # Check 3: MD5 hash (optional)
    print(f"\n[3/3] Checking MD5 hash...")
    if not check_md5:
        print(f"⊘ Skipping MD5 check (use --check-md5 to enable)")
        print(f"  Note: MD5 verification can take several minutes")
    else:
        print(f"  Computing MD5 hash (this may take a few minutes)...")
        actual_md5 = compute_md5(expected_path)
        if actual_md5 != expected_md5:
            print(f"✗ MD5 mismatch!")
            print(f"  Expected: {expected_md5}")
            print(f"  Actual:   {actual_md5}")
            print(f"  The file may be corrupted. Consider re-downloading.")
            return False
        print(f"✓ MD5 hash: {actual_md5}")

    print("\n" + "=" * 50)
    print("✓ All checks passed!")
    print("\nNext step: Run preprocessing script")
    print("  python scripts/preprocess_nyu.py")
    return True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Verify NYU Depth V2 dataset integrity")
    parser.add_argument(
        "--check-md5",
        action="store_true",
        help="Verify MD5 checksum (slow, can take several minutes)",
    )
    args = parser.parse_args()

    success = verify_dataset(check_md5=args.check_md5)
    sys.exit(0 if success else 1)
