#!/usr/bin/env python3
"""Build final ASVspoof 5 metadata parquets from parsed protocol data.

Reads protocol_metadata.parquet (produced by parse_protocols.py) and
codec_config.json, enriches with audio file paths, and writes:
  - data/metadata/train.parquet
  - data/metadata/dev.parquet
  - data/metadata/eval.parquet
  - data/metadata/statistics.json

Each parquet row is one utterance with columns:
  speaker_id, flac_path, flac_file_name, gender, attack_tag, attack_label,
  key (bonafide/spoof), codec, codec_q, codec_seed, set_type, track, asv_key,
  codec_info (JSON string), audio_md5
"""

import hashlib
import json
import os
import sys
from collections import Counter

import pandas as pd


def enrich_codec_info(df, codec_map):
    """Vectorized codec enrichment. Most rows have codec=None; only enrich those."""
    mask = df["codec"].notna() & (df["codec"] != "")
    codec_info_list = [None] * len(df)

    for idx in df[mask].index:
        row = df.loc[idx]
        codec = row["codec"]
        codec_q = row["codec_q"]
        info = None
        if codec in codec_map:
            entry = codec_map[codec]
            if isinstance(entry, dict):
                if "bitrate_kbps" in entry:
                    info = {
                        "codec": entry.get("codec"),
                        "codec_q": codec_q,
                        "bitrate_kbps": entry.get("bitrate_kbps"),
                    }
                else:
                    q = str(codec_q) if pd.notna(codec_q) else None
                    sub = entry.get(q, entry)
                    if isinstance(sub, dict):
                        info = {
                            "codec": sub.get("codec"),
                            "codec_q": codec_q,
                            "bitrate_kbps": sub.get("bitrate_kbps"),
                        }
        if info is None:
            info = {"codec": codec, "codec_q": codec_q}
        codec_info_list[idx] = json.dumps(info, ensure_ascii=False)

    df = df.copy()
    df["codec_info"] = codec_info_list
    return df


def build_metadata(
    metadata_parquet,
    codec_config_path,
    audio_root,
    output_dir,
):
    df = pd.read_parquet(metadata_parquet)
    codec_map = {}
    if os.path.exists(codec_config_path):
        with open(codec_config_path, "r", encoding="utf-8") as f:
            codec_map = json.load(f)

    print(f"Loaded {len(df)} rows from {metadata_parquet}")
    print(f"Codec configs: {len(codec_map)}")

    # Enrich with codec info (only rows with non-null codec)
    df = enrich_codec_info(df, codec_map)

    # Build FLAC paths using vectorized operations
    dir_map = {"train": "flac_T", "dev": "flac_D", "eval": "flac_E_eval"}
    df["set_type_dir"] = df["set_type"].map(dir_map)

    valid_name = df["flac_file_name"].notna()
    flac_paths = pd.Series([None] * len(df), index=df.index)
    # Construct full paths: <audio_root>/<set_type_dir>/<flac_file_name>.flac
    flac_paths[valid_name] = (
        audio_root
        + os.sep
        + df.loc[valid_name, "set_type_dir"].astype(str)
        + os.sep
        + df.loc[valid_name, "flac_file_name"].astype(str)
        + ".flac"
    )
    df["flac_path"] = flac_paths

    # Compute audio_md5: collect existing FLAC files via os.walk instead of
    # 2M+ per-row os.path.exists calls. This is efficient on Windows.
    existing_flac_set = set()
    for root, _dirs, files in os.walk(audio_root):
        for fname in files:
            if fname.endswith(".flac"):
                existing_flac_set.add(os.path.join(root, fname))

    # Mark which paths exist in filesystem
    df["flac_exists"] = df["flac_path"].isin(existing_flac_set)

    # Compute MD5 for existing files only
    audio_md5_list = [None] * len(df)
    for fpath in existing_flac_set:
        # Assign MD5 to rows whose flac_path matches this file
        mask = df["flac_path"] == fpath
        if mask.any():
            md5 = hashlib.md5()
            with open(fpath, "rb") as fh:
                for chunk in iter(lambda: fh.read(8192), b""):
                    md5.update(chunk)
            h = md5.hexdigest()
            # Use boolean indexing to assign
            for idx in df.index[mask]:
                audio_md5_list[idx] = h

    df["audio_md5"] = audio_md5_list

    # Rename speaker_gender -> gender
    df = df.rename(columns={"speaker_gender": "gender"})

    # Final column order
    final_cols = [
        "speaker_id",
        "flac_path",
        "flac_file_name",
        "flac_exists",
        "gender",
        "attack_tag",
        "attack_label",
        "key",
        "codec",
        "codec_q",
        "codec_seed",
        "set_type",
        "track",
        "asv_key",
        "codec_info",
        "audio_md5",
    ]
    df = df[final_cols]

    os.makedirs(output_dir, exist_ok=True)

    for set_type in ["train", "dev", "eval"]:
        subset = df[df["set_type"] == set_type]
        path = os.path.join(output_dir, f"{set_type}.parquet")
        subset.to_parquet(path, index=False)
        print(f"Wrote {path} ({len(subset)} rows)")

    # Statistics
    stats = {
        "total_rows": len(df),
        "by_set_type": {k: int(v) for k, v in df["set_type"].value_counts().to_dict().items()},
        "by_track": {k: int(v) for k, v in df["track"].astype(str).value_counts().to_dict().items()},
        "by_key": {k: int(v) for k, v in df["key"].dropna().value_counts().to_dict().items()},
        "by_attack_label": {k: int(v) for k, v in df["attack_label"].dropna().value_counts().to_dict().items()},
        "by_asv_key": {k: int(v) for k, v in df["asv_key"].dropna().value_counts().to_dict().items()},
        "speakers_by_set": {
            st: int(df[df["set_type"] == st]["speaker_id"].nunique())
            for st in ["train", "dev", "eval"]
        },
        "codec_configs": codec_map,
    }
    stats_path = os.path.join(output_dir, "statistics.json")
    with open(stats_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"Wrote {stats_path}")

    return df


def main():
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    metadata_dir = os.path.join(base, "data", "metadata")
    audio_root = os.path.join(base, "data", "raw")

    metadata_parquet = os.path.join(metadata_dir, "protocol_metadata.parquet")
    codec_config_path = os.path.join(metadata_dir, "codec_config.json")

    if not os.path.exists(metadata_parquet):
        print(f"Error: Protocol metadata not found: {metadata_parquet}")
        print("Run parse_protocols.py first.")
        sys.exit(1)

    print(f"Building metadata from: {metadata_parquet}")
    print(f"Audio root: {audio_root}")
    build_metadata(metadata_parquet, codec_config_path, audio_root, metadata_dir)


if __name__ == "__main__":
    main()
