#!/usr/bin/env python3
"""Extract acoustic features from ASVspoof 5 FLAC files.

Reads a metadata parquet (train/dev/eval), extracts DSP features for each
FLAC that exists on disk, and writes a feature parquet with the same row count
(joined back to metadata via speaker_id/attack_label/key).
"""

import argparse
import os
import sys

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.stats import kurtosis, skew

FEATURE_COLS = [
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
]


def _safe_mean(x):
    m = float(np.nanmean(x)) if np.isfinite(np.nanmean(x)) else 0.0
    return float(np.nan_to_num(m))


def extract_features_from_file(flac_path):
    """Cargar un archivo FLAC y extraer features DSP."""
    audio, sr = sf.read(flac_path)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != 16000:
        audio = librosa.resample(y=audio, orig_sr=sr, target_sr=16000)
        sr = 16000
    return _extract_dsp_features(audio, sr)


def _extract_dsp_features(audio, sr=16000):
    """Extraer features DSP clasicas."""
    # Energy RMS
    rms = float(np.mean(librosa.feature.rms(y=audio)[0]))
    if not np.isfinite(rms):
        rms = 0.0

    # Spectral Centroid
    cent = float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr)[0]))
    if not np.isfinite(cent):
        cent = 0.0

    # Spectral Rolloff (85% energia)
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]))
    if not np.isfinite(rolloff):
        rolloff = 0.0

    # Spectral Bandwidth
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]))
    if not np.isfinite(bandwidth):
        bandwidth = 0.0

    # Zero Crossing Rate
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(audio)[0]))
    if not np.isfinite(zcr):
        zcr = 0.0

    # MFCC con delta (4 primeros coeficientes)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=4)
    mfcc_delta = librosa.feature.delta(mfcc)

    mfcc_1 = float(np.nanmean(mfcc[0])) if mfcc.shape[0] > 0 else 0.0
    mfcc_2 = float(np.nanmean(mfcc[1])) if mfcc.shape[0] > 1 else 0.0
    mfcc_3 = float(np.nanmean(mfcc[2])) if mfcc.shape[0] > 2 else 0.0
    mfcc_4 = float(np.nanmean(mfcc[3])) if mfcc.shape[0] > 3 else 0.0
    mfcc_delta_1 = float(np.nanmean(mfcc_delta[0])) if mfcc_delta.shape[0] > 0 else 0.0

    skewness = float(skew(audio))
    if not np.isfinite(skewness):
        skewness = 0.0
    kurt = float(kurtosis(audio))
    if not np.isfinite(kurt):
        kurt = 0.0

    return {
        "rms_energy": rms,
        "spectral_centroid": cent,
        "spectral_rolloff": rolloff,
        "spectral_bandwidth": bandwidth,
        "zcr": zcr,
        "mfcc_1": float(np.nan_to_num(mfcc_1)),
        "mfcc_2": float(np.nan_to_num(mfcc_2)),
        "mfcc_3": float(np.nan_to_num(mfcc_3)),
        "mfcc_4": float(np.nan_to_num(mfcc_4)),
        "mfcc_delta_1": float(np.nan_to_num(mfcc_delta_1)),
        "skewness": float(np.nan_to_num(skewness)),
        "kurtosis": float(np.nan_to_num(kurt)),
    }


def main():
    parser = argparse.ArgumentParser(description="Extract DSP features from ASVspoof 5 audio")
    parser.add_argument("--metadata", required=True, help="Path to parquet metadata")
    parser.add_argument("--audio-root", required=True, help="Root directory containing FLAC files")
    parser.add_argument("--output", required=True, help="Output parquet with features")
    args = parser.parse_args()

    df = pd.read_parquet(args.metadata)

    feature_rows = []
    for _, row in df.iterrows():
        feats = {c: None for c in FEATURE_COLS}
        flac_path = row["flac_path"]
        if flac_path is not None and row["flac_exists"] and os.path.exists(flac_path):
            try:
                feats.update(extract_features_from_file(flac_path))
            except Exception as exc:  # pragma: no cover - defensive
                print(f"WARNING: Error extracting {flac_path}: {exc}")
        feats["speaker_id"] = row["speaker_id"]
        feats["attack_label"] = row["attack_label"]
        feats["key"] = row["key"]
        feats["flac_path"] = flac_path
        feature_rows.append(feats)

    result = pd.DataFrame(feature_rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    result.to_parquet(args.output, index=False)
    print(f"Wrote {args.output} ({len(result)} rows)")


if __name__ == "__main__":
    main()
