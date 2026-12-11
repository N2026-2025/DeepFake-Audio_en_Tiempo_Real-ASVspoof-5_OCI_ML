"""Tests for extract_features.py - ASVspoof 5 DSP features extraction."""
import os
import sys
import tempfile

import librosa
import numpy as np
import pytest

# Add scripts to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from extract_features import extract_features_from_file

# Create synthetic FLAC with librosa for testing
_T_SAMPLE_RATE = 16000
_SECS = 0.5
_N_SAMPLES = int(_T_SAMPLE_RATE * _SECS)


@pytest.fixture
def tmp_flac():
    """Create a temporary FLAC file with synthetic speech-like audio."""
    with tempfile.NamedTemporaryFile(suffix=".flac", delete=False) as f:
        path = f.name
    # Generate synthetic audio: mix of sines at various frequencies
    t = np.linspace(0, _SECS, _N_SAMPLES, endpoint=False)
    audio = np.sin(2 * np.pi * 440 * t) + 0.5 * np.sin(2 * np.pi * 880 * t)
    audio = audio.astype(np.float32)
    # Write FLAC
    import soundfile as sf
    sf.write(path, audio, _T_SAMPLE_RATE)
    yield path
    os.unlink(path)


class TestExtractFeaturesFromFile:
    """Test the DSP features extraction."""

    def test_extract_features_from_file_returns_dict(self, tmp_flac):
        """Extraction should return a dict with all FEATURE_COLS."""
        result = extract_features_from_file(tmp_flac)
        for col in [
            "rms_energy",
            "spectral_centroid",
            "spectral_rolloff",
            "spectral_bandwidth",
            "zcr",
            "mfcc_1",
            "mfcc_2",
            "mfcc_3",
            "mfcc_4",
            "mfcc_delta_1",
            "skewness",
            "kurtosis",
        ]:
            assert col in result, f"Missing feature column: {col}"
            assert isinstance(result[col], float), f"{col} should be float"
            assert not np.isnan(result[col]), f"{col} should not be NaN"

    def test_extract_features_output_ranges(self, tmp_flac):
        """Features should have reasonable ranges."""
        result = extract_features_from_file(tmp_flac)
        # RMS energy should be positive
        assert result["rms_energy"] > 0, f"rms_energy should be positive, got {result['rms_energy']}"
        # Spectral centroid should be around 3-8 kHz for speech-like audio
        assert 500 < result["spectral_centroid"] < 8000, (
            f"spectral_centroid {result['spectral_centroid']} outside expected range"
        )
        # ZCR should be between 0 and 1
        assert 0 <= result["zcr"] <= 1, f"zcr should be in [0,1], got {result['zcr']}"


def test_no_nan_features():
    """Even with tiny audio, features should be finite."""
    with tempfile.NamedTemporaryFile(suffix=".flac", delete=False) as f:
        path = f.name
    # Zero audio
    import soundfile as sf
    sf.write(path, np.zeros(_N_SAMPLES, dtype=np.float32), _T_SAMPLE_RATE)
    try:
        result = extract_features_from_file(path)
        for v in result.values():
            assert np.isfinite(v), f"Feature {v} is not finite"
    finally:
        os.unlink(path)
