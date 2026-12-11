"""Tests for train_model.py - LightGBM GroupKFold training and metrics."""
import os
import sys
import shutil
import tempfile

import numpy as np
import pandas as pd
import pytest

# Add scripts to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from train_model import (
    compute_eer,
    compute_min_dcf,
    train_spoof_detector,
    FEATURE_COLS,
)


def make_synthetic_features(n_rows=60, n_speakers=4, seed=42):
    """Create synthetic feature parquet for training tests."""
    rng = np.random.default_rng(seed)
    data = []
    for i in range(n_rows):
        spk = f"S_{i % n_speakers:03d}"
        is_spoof = rng.random() < 0.5
        row = {
            "speaker_id": spk,
            "attack_label": "A01" if is_spoof else "bonafide",
            "key": "spoof" if is_spoof else "bonafide",
            "flac_path": None,
            "flac_exists": False,
        }
        for c in FEATURE_COLS:
            # Give different audio characteristics to spoof vs bonafide
            if is_spoof:
                row[c] = rng.normal(loc=2.0, scale=1.0)
            else:
                row[c] = rng.normal(loc=0.5, scale=0.5)
        data.append(row)
    return pd.DataFrame(data)


class TestComputeEER:
    """Test the compute_eer function."""

    def test_compute_eer_perfect_separation(self):
        """Perfect separation should give EER=0."""
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.9, 0.8, 0.7, 0.6])
        eer, thr = compute_eer(y, scores)
        assert eer < 0.05, f"EER should be near 0, got {eer}"

    def test_compute_eer_reversed(self):
        """Reversed labels should give high EER."""
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.1, 0.2, 0.3, 0.4])
        eer, thr = compute_eer(y, scores)
        assert eer > 0.5, f"EER should be high, got {eer}"


class TestComputeMinDCF:
    """Test the compute_min_dcf function."""

    def test_compute_min_dcf_perfect_separation(self):
        """Perfect separation should give minDCF=0."""
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.9, 0.8, 0.7, 0.6])
        dcf, _ = compute_min_dcf(y, scores)
        assert dcf < 0.01, f"minDCF should be near 0, got {dcf}"


class TestTrainSpoofDetector:
    """Test the full training pipeline with synthetic data."""

    def setup_method(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.df = make_synthetic_features(n_rows=60, n_speakers=4)

    def teardown_method(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_train_creates_model_files(self):
        """Training should create fold models and metrics."""
        train_path = os.path.join(self.tmp_dir, "train_features.parquet")
        self.df.to_parquet(train_path, index=False)
        output_dir = os.path.join(self.tmp_dir, "models")

        oof, metrics = train_spoof_detector(train_path, None, output_dir, n_splits=3)

        # Check model files exist
        for i in range(1, 4):
            f = os.path.join(output_dir, f"spoof_detector_fold{i}.pkl")
            assert os.path.exists(f), f"Missing fold model: {f}"

        # Check metrics file
        metrics_path = os.path.join(output_dir, "training_metrics.pkl")
        assert os.path.exists(metrics_path)
        assert "oof_eer" in metrics
        assert "fold_metrics" in metrics

    def test_train_metrics_values(self):
        """Metrics should contain valid statistics."""
        train_path = os.path.join(self.tmp_dir, "train_features.parquet")
        self.df.to_parquet(train_path, index=False)
        output_dir = os.path.join(self.tmp_dir, "models")

        oof, metrics = train_spoof_detector(train_path, None, output_dir, n_splits=3)

        assert 0 <= metrics["oof_eer"] <= 1
        assert 0 <= metrics["oof_min_dcf"] <= 1
        assert 0 <= metrics["oof_auc"] <= 1
        assert len(metrics["fold_metrics"]) == 3

    def test_train_requires_features(self):
        """Should raise RuntimeError if no feature columns."""
        df = pd.DataFrame({
            "speaker_id": ["S1", "S1", "S2", "S2"],
            "attack_label": ["bonafide", "A01", "bonafide", "A01"],
            "key": ["bonafide", "spoof", "bonafide", "spoof"],
        })
        train_path = os.path.join(self.tmp_dir, "bad.parquet")
        df.to_parquet(train_path, index=False)
        with pytest.raises(RuntimeError):
            train_spoof_detector(train_path, None, os.path.join(self.tmp_dir, "out"))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
