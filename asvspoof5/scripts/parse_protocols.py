#!/usr/bin/env python3
"""Parse ASVspoof 5 protocol files into a unified metadata DataFrame.

Protocol files (already extracted to data/protocols/):
  - ASVspoof5.train.tsv          (Track 1, training, 10 cols)
  - ASVspoof5.dev.track_1.tsv   (Track 1, dev, 10 cols)
  - ASVspoof5.eval.track_1.tsv  (Track 1, eval, 10 cols)
  - ASVspoof5.dev.track_2.trial.tsv (Track 2, dev trials, 5 cols)
  - ASVspoof5.dev.track_2.enroll.tsv (Track 2, dev enroll, 2 cols)
  - ASVspoof5.eval.track_2.trial.tsv (Track 2, eval trials, 5 cols)
  - ASVspoof5.eval.track_2.enroll.tsv (Track 2, eval enroll, 2 cols)
  - ASVspoof5.codec.config.csv  (codec config mapping)

Outputs:
  - data/metadata/protocol_metadata.parquet (all utterances)
  - data/metadata/track1_train.parquet, track1_dev.parquet, track1_eval.parquet
  - data/metadata/track2_trials.parquet, track2_enroll.parquet

Row schema (unified):
  speaker_id, flac_file_name, speaker_gender, codec, codec_q, codec_seed,
  attack_tag, attack_label, key, asv_key, set_type, track
"""

import os
import sys
import json
import pandas as pd


# Column definitions
COL_SPEAKER_ID = "speaker_id"
COL_FLAC_FILE_NAME = "flac_file_name"
COL_SPEAKER_GENDER = "speaker_gender"
COL_CODEC = "codec"
COL_CODEC_Q = "codec_q"
COL_CODEC_SEED = "codec_seed"
COL_ATTACK_TAG = "attack_tag"
COL_ATTACK_LABEL = "attack_label"
COL_KEY = "key"
COL_ASV_KEY = "asv_key"
COL_SET_TYPE = "set_type"
COL_TRACK = "track"

PROTOCOL_DIR = None  # set in main


def read_tsv(path):
    """Read a whitespace-separated TSV file (first line may be header)."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) == 1:
                continue  # skip header or empty
            rows.append(parts)
    return rows


def read_csv(path):
    return pd.read_csv(path, dtype=str)


def parse_track1_file(path, set_type):
    """Parse track_1 style files (10 columns).

    Columns: SPEAKER_ID FLAC_FILE_NAME SPEAKER_GENDER CODEC CODEC_Q CODEC_SEED ATTACK_TAG ATTACK_LABEL KEY TMP
    """
    rows = []
    for parts in read_tsv(path):
        if len(parts) != 10:
            raise ValueError(f"Expected 10 columns in {path}, got {len(parts)}: {parts}")
        (
            speaker_id,
            flac_file_name,
            speaker_gender,
            codec,
            codec_q,
            codec_seed,
            attack_tag,
            attack_label,
            key,
            _tmp,
        ) = parts
        row = {
            COL_SPEAKER_ID: speaker_id,
            COL_FLAC_FILE_NAME: flac_file_name,
            COL_SPEAKER_GENDER: speaker_gender,
            COL_CODEC: codec if codec != "-" else None,
            COL_CODEC_Q: codec_q if codec_q != "-" else None,
            COL_CODEC_SEED: codec_seed if codec_seed != "-" else None,
            COL_ATTACK_TAG: attack_tag if attack_tag != "-" else None,
            COL_ATTACK_LABEL: attack_label if attack_label != "-" else None,
            COL_KEY: key if key != "-" else None,
            COL_ASV_KEY: None,
            COL_SET_TYPE: set_type,
            COL_TRACK: 1,
        }
        rows.append(row)
    return rows


def parse_track2_trial_file(path, set_type):
    """Parse track_2 trial files (5 columns).

    Columns: TARGET_SPEAKER_ID FLAC_FILE_NAME TARGET_GENDER ATTACK_LABEL ASV_KEY
    """
    rows = []
    for parts in read_tsv(path):
        if len(parts) != 5:
            raise ValueError(f"Expected 5 columns in {path}, got {len(parts)}: {parts}")
        target_speaker_id, flac_file_name, target_gender, attack_label, asv_key = parts
        row = {
            COL_SPEAKER_ID: target_speaker_id,
            COL_FLAC_FILE_NAME: flac_file_name,
            COL_SPEAKER_GENDER: target_gender,
            COL_CODEC: None,
            COL_CODEC_Q: None,
            COL_CODEC_SEED: None,
            COL_ATTACK_TAG: None,
            COL_ATTACK_LABEL: attack_label if attack_label != "-" else None,
            COL_KEY: None,
            COL_ASV_KEY: asv_key if asv_key != "-" else None,
            COL_SET_TYPE: set_type,
            COL_TRACK: 2,
        }
        rows.append(row)
    return rows


def parse_track2_enroll_file(path, set_type):
    """Parse track_2 enroll files (2 columns).

    Columns: TARGET_SPEAKER_ID FLAC_FILE_NAMES (comma-separated)
    Each row is the target speaker's enrollment utterance list.
    We emit one row per enrollment file, all sharing the target speaker ID.
    """
    rows = []
    for parts in read_tsv(path):
        if len(parts) != 2:
            raise ValueError(f"Expected 2 columns in {path}, got {len(parts)}: {parts}")
        target_speaker_id, flac_file_names = parts
        file_list = [f for f in flac_file_names.split(",") if f]
        for fname in file_list:
            row = {
                COL_SPEAKER_ID: target_speaker_id,
                COL_FLAC_FILE_NAME: fname,
                COL_SPEAKER_GENDER: None,
                COL_CODEC: None,
                COL_CODEC_Q: None,
                COL_CODEC_SEED: None,
                COL_ATTACK_TAG: None,
                COL_ATTACK_LABEL: None,
                COL_KEY: None,
                COL_ASV_KEY: None,
                COL_SET_TYPE: set_type,
                COL_TRACK: 2,
            }
            rows.append(row)
    return rows


def parse_codec_config(path):
    """Parse codec config CSV, returns dict mapping codec token -> bitrate info."""
    df = read_csv(path)
    codec_map = {}
    for _, row in df.iterrows():
        codec = row["ID"]
        codec_map[codec] = {
            "codec": row["CODEC"],
            "codec_q": row["CODEC_Q"],
            "bitrate_kbps": row["Bitrate(kbps)"],
        }
    return codec_map


def parse_all_protocols(protocol_dir):
    """Parse all protocol files and return (rows, codec_map)."""
    rows = []

    # Track 1 files
    train_rows = parse_track1_file(
        os.path.join(protocol_dir, "ASVspoof5.train.tsv"), "train"
    )
    rows.extend(train_rows)
    dev_track1_rows = parse_track1_file(
        os.path.join(protocol_dir, "ASVspoof5.dev.track_1.tsv"), "dev"
    )
    rows.extend(dev_track1_rows)
    eval_track1_rows = parse_track1_file(
        os.path.join(protocol_dir, "ASVspoof5.eval.track_1.tsv"), "eval"
    )
    rows.extend(eval_track1_rows)

    # Track 2 files
    dev_trial_rows = parse_track2_trial_file(
        os.path.join(protocol_dir, "ASVspoof5.dev.track_2.trial.tsv"), "dev"
    )
    rows.extend(dev_trial_rows)
    dev_enroll_rows = parse_track2_enroll_file(
        os.path.join(protocol_dir, "ASVspoof5.dev.track_2.enroll.tsv"), "dev"
    )
    rows.extend(dev_enroll_rows)
    eval_trial_rows = parse_track2_trial_file(
        os.path.join(protocol_dir, "ASVspoof5.eval.track_2.trial.tsv"), "eval"
    )
    rows.extend(eval_trial_rows)
    eval_enroll_rows = parse_track2_enroll_file(
        os.path.join(protocol_dir, "ASVspoof5.eval.track_2.enroll.tsv"), "eval"
    )
    rows.extend(eval_enroll_rows)

    codec_map = parse_codec_config(os.path.join(protocol_dir, "ASVspoof5.codec.config.csv"))

    return rows, codec_map


def write_outputs(rows, codec_map, output_dir):
    """Write parquet outputs."""
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(rows)
    # Keep column order consistent
    cols = [
        COL_SPEAKER_ID,
        COL_FLAC_FILE_NAME,
        COL_SPEAKER_GENDER,
        COL_CODEC,
        COL_CODEC_Q,
        COL_CODEC_SEED,
        COL_ATTACK_TAG,
        COL_ATTACK_LABEL,
        COL_KEY,
        COL_ASV_KEY,
        COL_SET_TYPE,
        COL_TRACK,
    ]
    df = df[cols]
    # fillna not needed; parquet handles NaN natively; ensure dtypes are consistent

    # Main metadata parquet (all rows)
    main_path = os.path.join(output_dir, "protocol_metadata.parquet")
    df.to_parquet(main_path, index=False)
    print(f"Wrote {main_path} ({len(df)} rows)")

    # Per set_type outputs
    for set_type in ["train", "dev", "eval"]:
        subset = df[df[COL_SET_TYPE] == set_type]
        path = os.path.join(output_dir, f"set_{set_type}.parquet")
        subset.to_parquet(path, index=False)
        print(f"Wrote {path} ({len(subset)} rows)")

    # Track 1 subset (bonafide/spoof detection)
    track1 = df[df[COL_TRACK] == 1]
    for set_type in ["train", "dev", "eval"]:
        subset = track1[track1[COL_SET_TYPE] == set_type]
        path = os.path.join(output_dir, f"track1_{set_type}.parquet")
        subset.to_parquet(path, index=False)
        print(f"Wrote {path} ({len(subset)} rows)")

    # Track 2 trials (from trial files)
    trials = df[df[COL_ASV_KEY].notna()]
    path = os.path.join(output_dir, "track2_trials.parquet")
    trials.to_parquet(path, index=False)
    print(f"Wrote {path} ({len(trials)} rows)")

    # Track 2 enrollments (from enroll files - rows with only speaker + filename)
    enroll = df[df[COL_ATTACK_TAG].isna() & df[COL_ASV_KEY].isna()]
    path = os.path.join(output_dir, "track2_enroll.parquet")
    enroll.to_parquet(path, index=False)
    print(f"Wrote {path} ({len(enroll)} rows)")

    # Also save codec map as JSON
    codec_map_path = os.path.join(output_dir, "codec_config.json")
    with open(codec_map_path, "w", encoding="utf-8") as f:
        json.dump(codec_map, f, indent=2)
    print(f"Wrote {codec_map_path}")


def main():
    global PROTOCOL_DIR
    protocol_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "data", "protocols"
    )
    protocol_dir = os.path.abspath(protocol_dir)
    output_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "data", "metadata"
    )
    output_dir = os.path.abspath(output_dir)

    if not os.path.isdir(protocol_dir):
        print(f"Error: Protocol directory not found: {protocol_dir}")
        print("Extract ASVspoof5_protocols.tar.gz into data/protocols/ first.")
        sys.exit(1)

    print(f"Parsing protocols from: {protocol_dir}")
    rows, codec_map = parse_all_protocols(protocol_dir)
    print(f"Parsed {len(rows)} rows")
    print(f"Codec configs: {len(codec_map)}")

    write_outputs(rows, codec_map, output_dir)


if __name__ == "__main__":
    main()