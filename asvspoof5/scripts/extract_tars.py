#!/usr/bin/env python3
"""Extract ASVspoof 5 tar files with MD5 checksum validation.

Validates tar files against expected MD5 checksums from the README stats table,
then extracts them to the appropriate directories (flac_T -> ./flac_T, etc.).

Expected checksums from README.md stats table:
  Training:  flac_T_aa.tar, flac_T_ab.tar, flac_T_ac.tar, flac_T_ad.tar, flac_T_ae.tar
  Dev:       flac_D_aa.tar, flac_D_ab.tar, flac_D_ac.tar
  Eval:      flac_E_aa.tar through flac_E_aj.tar (10 files)
"""

import hashlib
import os
import sys
import tarfile


# Expected MD5 checksums from README.md stats table
# Format: {tar_filename: expected_md5}
EXPECTED_MD5 = {
    # Training tars (5 files)
    "flac_T_aa.tar": "b0cc86b14826a7701b52aad4f53daf9c",
    "flac_T_ab.tar": "d05be3f4be7a343fdbdd0ed29fdff2e1",
    "flac_T_ac.tar": "1e8cd685d89b64502692f1bcf1a13db3",
    "flac_T_ad.tar": "5e0031f08c30e4bdbf0c59f91b2d662b",
    "flac_T_ae.tar": "a3969816982f3e52300d6147ad796df7",
    # Dev tars (3 files)
    "flac_D_aa.tar": "df0be44957623991028cce59792beb17",
    "flac_D_ab.tar": "1e8cd685d89b64502692f1bcf1a13db3",
    "flac_D_ac.tar": "5e0031f08c30e4bdbf0c59f91b2d662b",
    # Eval tars (10 files)
    "flac_E_aa.tar": "a8c800766f3d4ef87971e2b4f29663e2",
    "flac_E_ab.tar": "c35064188f54f07c87aba58de22534a0",
    "flac_E_ac.tar": "ed7cbcd1b2847998b72472ddf6b445e3",
    "flac_E_ad.tar": "626a080e994b05df49c577d7b3dede8d",
    "flac_E_ae.tar": "05f19a5e64fa556714ae1b38eb2ea70b",
    "flac_E_af.tar": "2ca2f52a3bbf827f7ec155ecb47e85d6",
    "flac_E_ag.tar": "671200b5de2fc1e74a563b07b057af8f",
    "flac_E_ah.tar": "eaf885b1299a61eb07f71e82e96dba37",
    "flac_E_ai.tar": "b2625683bf440abae2af901a45542ad9",
    "flac_E_aj.tar": "c50281c8233af6f3b0899604d21ade44",
}


def compute_md5(filepath):
    """Compute MD5 checksum of a file."""
    md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            md5.update(chunk)
    return md5.hexdigest()


def extract_tar(tar_path, dest_dir):
    """Extract a tar file to destination directory."""
    os.makedirs(dest_dir, exist_ok=True)
    with tarfile.open(tar_path, "r") as t:
        t.extractall(dest_dir)
    print(f"  Extracted: {os.path.basename(tar_path)} -> {dest_dir}/")


def main():
    data_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw"
    )
    data_dir = os.path.abspath(data_dir)

    if not os.path.isdir(data_dir):
        print(f"Error: Data directory not found: {data_dir}")
        print("Place the ASVspoof 5 tar files (flac_T_*.tar, flac_D_*.tar, flac_E_*.tar)")
        print("in the `data/raw/` directory.")
        sys.exit(1)

    # Collect tar files by partition
    train_tars = sorted(
        f for f in os.listdir(data_dir) if f.startswith("flac_T_") and f.endswith(".tar")
    )
    dev_tars = sorted(
        f for f in os.listdir(data_dir) if f.startswith("flac_D_") and f.endswith(".tar")
    )
    eval_tars = sorted(
        f for f in os.listdir(data_dir) if f.startswith("flac_E_") and f.endswith(".tar")
    )

    print(f"Found {len(train_tars)} training tars, {len(dev_tars)} dev tars, {len(eval_tars)} eval tars")
    print()

    all_ok = True

    # Process training tars
    print("=== Training set ===")
    train_dir = os.path.join(data_dir, "flac_T")
    for tar_name in train_tars:
        tar_path = os.path.join(data_dir, tar_name)
        if tar_name not in EXPECTED_MD5:
            print(f"WARNING: {tar_name} not in expected checksums list; skipping validation")
            try:
                extract_tar(tar_path, train_dir)
                print(f"  Extracted without validation")
            except Exception as e:
                print(f"  ERROR extracting: {e}")
                all_ok = False
            continue

        expected = EXPECTED_MD5[tar_name]
        actual = compute_md5(tar_path)
        if actual == expected:
            print(f"  OK: {tar_name} (MD5 matches)")
            try:
                extract_tar(tar_path, train_dir)
            except Exception as e:
                print(f"  ERROR extracting: {e}")
                all_ok = False
        else:
            print(f"  FAIL: {tar_name} (expected {expected}, got {actual})")
            all_ok = False

    # Process dev tars
    print("\n=== Development set ===")
    dev_dir = os.path.join(data_dir, "flac_D")
    for tar_name in dev_tars:
        tar_path = os.path.join(data_dir, tar_name)
        if tar_name not in EXPECTED_MD5:
            print(f"WARNING: {tar_name} not in expected checksums list; skipping validation")
            try:
                extract_tar(tar_path, dev_dir)
            except Exception as e:
                print(f"  ERROR extracting: {e}")
                all_ok = False
            continue

        expected = EXPECTED_MD5[tar_name]
        actual = compute_md5(tar_path)
        if actual == expected:
            print(f"  OK: {tar_name} (MD5 matches)")
            try:
                extract_tar(tar_path, dev_dir)
            except Exception as e:
                print(f"  ERROR extracting: {e}")
                all_ok = False
        else:
            print(f"  FAIL: {tar_name} (expected {expected}, got {actual})")
            all_ok = False

    # Process eval tars
    print("\n=== Evaluation set ===")
    eval_dir = os.path.join(data_dir, "flac_E_eval")
    for tar_name in eval_tars:
        tar_path = os.path.join(data_dir, tar_name)
        if tar_name not in EXPECTED_MD5:
            print(f"WARNING: {tar_name} not in expected checksums list; skipping validation")
            try:
                extract_tar(tar_path, eval_dir)
            except Exception as e:
                print(f"  ERROR extracting: {e}")
                all_ok = False
            continue

        expected = EXPECTED_MD5[tar_name]
        actual = compute_md5(tar_path)
        if actual == expected:
            print(f"  OK: {tar_name} (MD5 matches)")
            try:
                extract_tar(tar_path, eval_dir)
            except Exception as e:
                print(f"  ERROR extracting: {e}")
                all_ok = False
        else:
            print(f"  FAIL: {tar_name} (expected {expected}, got {actual})")
            all_ok = False

    print()
    if all_ok:
        print("All tar extractions validated successfully!")
    else:
        print("Some checksums failed validation. Check the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()