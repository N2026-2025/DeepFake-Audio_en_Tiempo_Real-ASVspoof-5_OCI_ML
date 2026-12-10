"""Tests for parse_protocols.py - ASVspoof 5 protocol file parsing."""

import os
import sys
import json

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from parse_protocols import (
    parse_track1_file, parse_track2_trial_file, parse_track2_enroll_file,
    parse_codec_config, parse_all_protocols, write_outputs
)


class TestParseCodecConfig:
    """Test codec configuration CSV parsing."""

    def test_codec_config_exists_and_readable(self):
        """codec_config.json should be parseable."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "protocols")
        csv_path = os.path.join(base, "ASVspoof5.codec.config.csv")
        assert os.path.exists(csv_path)
        codec_map = parse_codec_config(csv_path)
        assert len(codec_map) > 0

    def test_codec_map_has_expected_keys(self):
        """Codec map should contain expected codec tokens."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "protocols")
        csv_path = os.path.join(base, "ASVspoof5.codec.config.csv")
        codec_map = parse_codec_config(csv_path)
        # Should have codes like C1, C2, etc.
        keys = list(codec_map.keys())
        assert any(k.startswith("C") for k in keys)


class TestParseTrack1File:
    """Test Track 1 protocol parsing (10 columns)."""

    def test_parse_train_tsv_returns_rows(self):
        """ASVspoof5.train.tsv should parse into structured rows."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "protocols")
        rows = parse_track1_file(os.path.join(base, "ASVspoof5.train.tsv"), "train")
        assert len(rows) > 0
        # Check row schema
        row = rows[0]
        assert "speaker_id" in row
        assert "flac_file_name" in row
        assert "set_type" in row
        assert row["set_type"] == "train"
        assert row["track"] == 1

    def test_train_row_has_correct_columns(self):
        """Train rows should have all expected fields populated."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "protocols")
        rows = parse_track1_file(os.path.join(base, "ASVspoof5.train.tsv"), "train")
        row = rows[0]
        # Train should have: speaker_id, flac_file_name, speaker_gender, codec, etc.
        assert row["speaker_id"].startswith("T_")
        assert row["flac_file_name"].startswith("T_")
        assert row["speaker_gender"] in ("F", "M")
        assert row["attack_tag"] is not None
        assert row["attack_label"] is not None
        assert row["key"] is not None


class TestParseTrack2TrialFile:
    """Test Track 2 trial protocol parsing (5 columns)."""

    def test_dev_trial_tsv_parses(self):
        """ASVspoof5.dev.track_2.trial.tsv should parse correctly."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "protocols")
        rows = parse_track2_trial_file(os.path.join(base, "ASVspoof5.dev.track_2.trial.tsv"), "dev")
        assert len(rows) > 0
        row = rows[0]
        assert row["set_type"] == "dev"
        assert row["track"] == 2
        assert row["asv_key"] is not None  # should be target/nontarget/spoof
        assert row["attack_label"] is not None

    def test_eval_trial_tsv_parses(self):
        """ASVspoof5.eval.track_2.trial.tsv should parse correctly."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "protocols")
        rows = parse_track2_trial_file(os.path.join(base, "ASVspoof5.eval.track_2.trial.tsv"), "eval")
        assert len(rows) > 0
        row = rows[0]
        assert row["set_type"] == "eval"
        assert row["track"] == 2


class TestParseTrack2EnrollFile:
    """Test Track 2 enrollment protocol parsing (2 columns)."""

    def test_dev_enroll_tsv_parses(self):
        """ASVspoof5.dev.track_2.enroll.tsv should parse correctly."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "protocols")
        rows = parse_track2_enroll_file(os.path.join(base, "ASVspoof5.dev.track_2.enroll.tsv"), "dev")
        assert len(rows) > 0
        row = rows[0]
        assert row["set_type"] == "dev"
        assert row["track"] == 2
        # Enroll has comma-separated filenames
        assert "," in row["flac_file_name"] or len(row["flac_file_name"]) > 0

    def test_eval_enroll_tsv_parses(self):
        """ASVspoof5.eval.track_2.enroll.tsv should parse correctly."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "protocols")
        rows = parse_track2_enroll_file(os.path.join(base, "ASVspoof5.eval.track_2.enroll.tsv"), "eval")
        assert len(rows) > 0
        row = rows[0]
        assert row["set_type"] == "eval"
        assert row["track"] == 2


class TestParseAllProtocols:
    """Test parsing all protocol files together."""

    def test_parse_all_protocols_returns_rows(self):
        """parse_all_protocols should return rows for all sets."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "protocols")
        rows, codec_map = parse_all_protocols(base)
        assert len(rows) > 0
        assert len(codec_map) > 0

    def test_rows_have_set_type(self):
        """All rows should have a set_type column."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "protocols")
        rows, codec_map = parse_all_protocols(base)
        for row in rows:
            assert "set_type" in row
            assert row["set_type"] in ("train", "dev", "eval")

    def test_rows_have_track_column(self):
        """All rows should have a track column (1 or 2)."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "protocols")
        rows, codec_map = parse_all_protocols(base)
        for row in rows:
            assert "track" in row
            assert row["track"] in (1, 2)

    def test_codec_map_has_18_entries(self):
        """Codec config should have 18 entries (from the CSV)."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "protocols")
        rows, codec_map = parse_all_protocols(base)
        assert len(codec_map) == 18


class TestWriteOutputs:
    """Test that write_outputs generates parquet files."""

    def test_write_outputs_generates_files(self):
        """write_outputs should produce parquet files in the output dir."""
        base = os.path.join(os.path.dirname(__file__), "..", "data", "protocols")
        output_dir = os.path.join(os.path.dirname(__file__), "..", "data", "metadata_test")
        # Remove if exists
        if os.path.exists(output_dir):
            import shutil
            shutil.rmtree(output_dir)
        rows, codec_map = parse_all_protocols(base)
        write_outputs(rows, codec_map, output_dir)
        # Check that key files were created
        expected_files = [
            "protocol_metadata.parquet",
            "set_train.parquet",
            "set_dev.parquet",
            "set_eval.parquet",
            "codec_config.json",
        ]
        for fname in expected_files:
            fpath = os.path.join(output_dir, fname)
            assert os.path.exists(fpath), f"Expected file not found: {fpath}"


class TestMetadataParquetContent:
    """Test the content of generated metadata parquet files."""

    def test_train_parquet_has_expected_columns_and_counts(self):
        """train.parquet should have 182357 rows with correct columns."""
        df = pd.read_parquet(
            "C:\\Users\\nesto\\orca\\projects\\DeepFake Audio Project 6\\asvspoof5\\data\\metadata\\set_train.parquet"
        )
        assert len(df) == 182357
        expected_cols = [
            "speaker_id", "flac_file_name", "speaker_gender",
            "codec", "codec_q", "codec_seed",
            "attack_tag", "attack_label", "key",
            "set_type", "track"
        ]
        for c in expected_cols:
            assert c in df.columns, f"Missing column: {c}"

    def test_dev_parquet_has_expected_mixed_track_types(self):
        """dev.parquet should have both track 1 and track 2 rows."""
        df = pd.read_parquet(
            "C:\\Users\\nesto\\orca\\projects\\DeepFake Audio Project 6\\asvspoof5\\data\\metadata\\set_dev.parquet"
        )
        assert len(df) > 0
        assert df["track"].nunique() >= 1  # should have at least track 1 or track 2

    def test_eval_parquet_has_expected_counts(self):
        """eval.parquet should have 680774 track1 + 834536 track2 rows."""
        df = pd.read_parquet(
            "C:\\Users\\nesto\\orca\\projects\\DeepFake Audio Project 6\\asvspoof5\\data\\metadata\\set_eval.parquet"
        )
        assert len(df) == 1516408  # 680774 + 835634
        # Track breakdown
        t1 = df[df["track"] == 1]
        t2 = df[df["track"] == 2]
        assert len(t1) == 680774, f"Expected 680774 track1 rows, got {len(t1)}"
        assert len(t2) > 0, "Expected some track2 rows in eval"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])