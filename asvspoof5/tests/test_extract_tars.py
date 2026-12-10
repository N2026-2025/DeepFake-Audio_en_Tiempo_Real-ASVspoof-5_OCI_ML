"""Tests for extract_tars.py - ASVspoof 5 tar extraction with MD5 validation."""

import hashlib
import os
import sys
import tempfile

import pandas as pd
import pytest

# Add scripts to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from extract_tars import EXPECTED_MD5, compute_md5, main


class TestExtractTarsMD5:
    """Test MD5 checksums match the README stats table."""

    def test_expected_md5_not_empty(self):
        """EXPECTED_MD5 dict should contain entries."""
        assert len(EXPECTED_MD5) > 0

    def test_md5_computation(self):
        """compute_md5 returns 32-char hex string."""
        # Create a temp file
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"test content")
            tmppath = f.name
        try:
            md5 = compute_md5(tmppath)
            assert isinstance(md5, str)
            assert len(md5) == 32
            # Verify it's hex
            int(md5, 16)
        finally:
            os.unlink(tmppath)


class TestExpectedMD5Values:
    """Test that expected MD5 values cover the three partitions."""

    @pytest.mark.parametrize("filename", [
        "flac_T_aa.tar", "flac_T_ab.tar", "flac_T_ac.tar",
        "flac_T_ad.tar", "flac_T_ae.tar",
    ])
    def test_training_tars_present(self, filename):
        """Training tar filenames should be in expected MD5 dict."""
        assert filename in EXPECTED_MD5

    @pytest.mark.parametrize("filename", [
        "flac_D_aa.tar", "flac_D_ab.tar", "flac_D_ac.tar",
    ])
    def test_dev_tars_present(self, filename):
        """Dev tar filenames should be in expected MD5 dict."""
        assert filename in EXPECTED_MD5

    @pytest.mark.parametrize("filename", [
        "flac_E_aa.tar", "flac_E_ab.tar", "flac_E_ac.tar",
        "flac_E_ad.tar", "flac_E_ae.tar",
        "flac_E_af.tar", "flac_E_ag.tar", "flac_E_ah.tar",
        "flac_E_ai.tar", "flac_E_aj.tar",
    ])
    def test_eval_tars_present(self, filename):
        """Eval tar filenames should be in expected MD5 dict."""
        assert filename in EXPECTED_MD5

    def test_all_checksums_are_32_char_hex(self):
        """All expected MD5 values should be valid 32-char hex strings."""
        for filename, expected in EXPECTED_MD5.items():
            assert len(expected) == 32, f"{filename}: expected length {len(expected)}"
            int(expected, 16)  # will raise if not hex


class TestComputeMD5:
    """Test the compute_md5 helper function."""

    def test_nonexistent_file(self):
        """compute_md5 raises FileNotFoundError for missing files."""
        with pytest.raises((FileNotFoundError, OSError)):
            compute_md5("/nonexistent/path/file.tar")

    def test_empty_file(self):
        """compute_md5 of empty file returns correct MD5."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            tmppath = f.name
        try:
            # Empty file MD5 should be d41d8cd98f00b204e9800998ecf8427e
            md5 = compute_md5(tmppath)
            assert md5 == "d41d8cd98f00b204e9800998ecf8427e"
        finally:
            os.unlink(tmppath)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])