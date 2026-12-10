"""Tests for build_metadata.py - ASVspoof 5 metadata enrichment."""

import json
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from build_metadata import build_metadata, enrich_codec_info


class TestEnrichCodecInfo:
    """Test the codec enrichment helper."""

    def test_enrich_codec_info_adds_column(self):
        """enrich_codec_info should add codec_info column."""
        # Create a small test dataframe
        df = pd.DataFrame({
            "codec": ["C05", None, "C11"],
            "codec_q": ["2", None, "4"],
        })
        codec_map = {
            "C05": {"codec": "opus_wb", "codec_q": "2", "bitrate_kbps": "24"},
            "C11": {"codec": "silk_wb", "codec_q": "4", "bitrate_kbps": "32"},
        }
        result = enrich_codec_info(df, codec_map)
        assert "codec_info" in result.columns
        assert len(result) == len(df)

    def test_enrich_codec_info_populates_json(self):
        """Rows with valid codec should get JSON codec_info."""
        df = pd.DataFrame({
            "codec": ["C05", None],
            "codec_q": ["2", None],
        })
        codec_map = {
            "C05": {"codec": "opus_wb", "codec_q": "2", "bitrate_kbps": "24"},
        }
        result = enrich_codec_info(df, codec_map)
        # First row should have JSON string
        assert result.iloc[0]["codec_info"] is not None
        # Second row (no codec) should be None
        assert result.iloc[1]["codec_info"] is None

    def test_enrich_codec_info_json_is_valid(self):
        """The codec_info JSON should be parseable."""
        df = pd.DataFrame({"codec": ["C05"], "codec_q": ["2"]})
        codec_map = {"C05": {"codec": "opus_wb", "codec_q": "2", "bitrate_kbps": "24"}}
        result = enrich_codec_info(df, codec_map)
        info_str = result.iloc[0]["codec_info"]
        info = json.loads(info_str)
        assert info["codec"] == "opus_wb"
        assert info["bitrate_kbps"] == "24"


class TestBuildMetadata:
    """Test the main build_metadata function."""

    def test_build_metadata_generates_parquet_files(self):
        """build_metadata should write train/dev/eval parquet files."""
        metadata_parquet = os.path.join(
            os.path.dirname(__file__), "..", "data", "metadata", "protocol_metadata.parquet"
        )
        codec_config_path = os.path.join(
            os.path.dirname(__file__), "..", "data", "metadata", "codec_config.json"
        )
        audio_root = os.path.join(
            os.path.dirname(__file__), "..", "data", "raw"
        )
        output_dir = os.path.join(
            os.path.dirname(__file__), "..", "data", "metadata_test_build"
        )

        # Clean up if exists
        if os.path.exists(output_dir):
            import shutil
            shutil.rmtree(output_dir)

        # Run build_metadata
        df = build_metadata(metadata_parquet, codec_config_path, audio_root, output_dir)

        # Verify outputs exist
        for set_type in ["train", "dev", "eval"]:
            path = os.path.join(output_dir, f"{set_type}.parquet")
            assert os.path.exists(path), f"Missing {set_type}.parquet"

        # Verify statistics.json
        stats_path = os.path.join(output_dir, "statistics.json")
        assert os.path.exists(stats_path)
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
        assert stats["total_rows"] > 0
        assert "by_set_type" in stats

    def test_build_metadata_output_columns(self):
        """Output parquet should have all required columns."""
        metadata_parquet = os.path.join(
            os.path.dirname(__file__), "..", "data", "metadata", "protocol_metadata.parquet"
        )
        codec_config_path = os.path.join(
            os.path.dirname(__file__), "..", "data", "metadata", "codec_config.json"
        )
        audio_root = os.path.join(
            os.path.dirname(__file__), "..", "data", "raw"
        )
        output_dir = os.path.join(
            os.path.dirname(__file__), "..", "data", "metadata_test_build2"
        )

        if os.path.exists(output_dir):
            import shutil
            shutil.rmtree(output_dir)

        df = build_metadata(metadata_parquet, codec_config_path, audio_root, output_dir)

        expected_cols = [
            "speaker_id", "flac_path", "flac_file_name",
            "flac_exists", "gender", "attack_tag",
            "attack_label", "key", "codec", "codec_q",
            "codec_seed", "set_type", "track",
            "asv_key", "codec_info", "audio_md5"
        ]
        for col in expected_cols:
            assert col in df.columns, f"Missing column: {col}"


class TestStatistics:
    """Test the statistics.json output."""

    def test_statistics_has_expected_keys(self):
        """Statistics should have all expected top-level keys."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "metadata")
        stats_path = os.path.join(base, "statistics.json")
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)

        expected_keys = [
            "total_rows", "by_set_type", "by_track",
            "by_key", "by_attack_label", "by_asv_key",
            "speakers_by_set", "codec_configs"
        ]
        for key in expected_keys:
            assert key in stats, f"Missing statistics key: {key}"

    def test_statistics_total_rows_matches_sum(self):
        """total_rows should equal sum of by_set_type."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "metadata")
        stats_path = os.path.join(base, "statistics.json")
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)

        total = stats["total_rows"]
        by_set = stats["by_set_type"]
        assert total == sum(by_set.values()), f"Total {total} != sum {sum(by_set.values())}"

    def test_speakers_by_set_has_three_entries(self):
        """speakers_by_set should have train, dev, eval entries."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "metadata")
        stats_path = os.path.join(base, "statistics.json")
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)

        speakers = stats["speakers_by_set"]
        assert "train" in speakers
        assert "dev" in speakers
        assert "eval" in speakers

    def test_train_speakers_count(self):
        """Training set should have 400 unique speakers (per README)."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "metadata")
        stats_path = os.path.join(base, "statistics.json")
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)

        # README says training has 400 speakers
        assert stats["speakers_by_set"]["train"] == 400

    def test_dev_speakers_count(self):
        """Dev set should have 785 unique speakers (per README)."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "metadata")
        stats_path = os.path.join(base, "statistics.json")
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)

        # README says dev has 785 speakers
        assert stats["speakers_by_set"]["dev"] == 785


class TestFlacPathConstruction:
    """Test FLAC path construction logic."""

    def test_flac_path_format(self):
        """FLAC paths should follow expected directory structure."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "metadata")
        df = pd.read_parquet(os.path.join(base, "train.parquet"))
        # All train paths should contain flac_T
        train_paths = df["flac_path"].dropna()
        assert all("flac_T" in p for p in train_paths)

        df_dev = pd.read_parquet(os.path.join(base, "dev.parquet"))
        dev_paths = df_dev["flac_path"].dropna()
        assert all("flac_D" in p for p in dev_paths)

        df_eval = pd.read_parquet(os.path.join(base, "eval.parquet"))
        eval_paths = df_eval["flac_path"].dropna()
        assert all("flac_E_eval" in p for p in eval_paths)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])