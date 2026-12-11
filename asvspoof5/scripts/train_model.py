#!/usr/bin/env python3
"""Train LightGBM spoof detector on ASVspoof 5 Track 1 with GroupKFold."""

import argparse
import json
import os

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

METADATA_COLS_EXCLUDE = [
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
    "set_type_dir",
]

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


def compute_eer(y_true, y_score):
    """Compute Equal Error Rate via threshold sweep."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    pos = (y_true == 1)
    neg = (y_true == 0)
    n_pos = np.sum(pos)
    n_neg = np.sum(neg)
    if n_pos == 0 or n_neg == 0:
        return 1.0, 0.5

    # Search thresholds in sorted score space
    thresholds = np.unique(np.concatenate([
        [y_score.min() - 1e-9],
        y_score,
        [y_score.max() + 1e-9],
    ]))

    best_eer, best_thr = 1.0, 0.5
    for t in thresholds:
        y_pred = (y_score >= t)
        pmiss = np.sum(pos & ~y_pred) / n_pos
        pfa = np.sum(neg & y_pred) / n_neg
        diff = abs(pmiss - pfa)
        if diff < best_eer:
            best_eer = (pmiss + pfa) / 2.0
            best_thr = float(t)
    return float(best_eer), float(best_thr)


def compute_min_dcf(y_true, y_score, c_miss=1, c_fa=10, pi_spf=0.05):
    """Compute minimum DCF per ASVspoof evaluation plan."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    thresholds = np.unique(np.concatenate([[y_score.min() - 1e-9], y_score, [y_score.max() + 1e-9]]))
    pos = (y_true == 1)
    neg = (y_true == 0)
    n_pos = np.sum(pos)
    n_neg = np.sum(neg)
    if n_pos == 0 or n_neg == 0:
        return 1.0, 0.5

    best_dcf, best_thr = float("inf"), 0.5
    for t in thresholds:
        y_pred = (y_score >= t)
        pmiss = np.sum(pos & ~y_pred) / n_pos
        pfa = np.sum(neg & y_pred) / n_neg
        dcf = pi_spf * c_miss * pmiss + (1 - pi_spf) * c_fa * pfa
        if dcf < best_dcf:
            best_dcf, best_thr = float(dcf), float(t)
    return float(best_dcf), float(best_thr)


def train_spoof_detector(train_path, dev_path, output_dir, n_splits=5):
    """Train LightGBM ensemble with GroupKFold. Returns (oof_preds, metrics)."""
    train = pd.read_parquet(train_path)
    # Dev is loaded only to assert it exists when provided; training uses train split.
    if dev_path and os.path.exists(dev_path):
        _ = pd.read_parquet(dev_path).shape

    if "attack_label" not in train.columns:
        raise ValueError("train parquet must contain 'attack_label'")

    # Filter to extracted features only when available
    available = [c for c in FEATURE_COLS if c in train.columns]
    if available:
        feature_cols = available
    else:
        raise RuntimeError(
            "No audio features found. Run extract_features.py first: "
            "python -m asvspoof5.scripts.extract_features --metadata ... "
            "--audio-root ... --output ..."
        )

    # Target: 1 = spoof, 0 = bonafide
    y_train = (train["attack_label"] != "bonafide").astype(int).values
    groups = train["speaker_id"].values

    # Drop rows with all-NaN features (missing FLAC) to avoid training on noise
    row_valid = train[feature_cols].notna().any(axis=1).values
    if not row_valid.all():
        print(f"Dropped {np.sum(~row_valid)} rows with no features (missing FLAC)")
    X = train[feature_cols].values[row_valid]
    y = y_train[row_valid]
    g = groups[row_valid]

    # Prepare a DataFrame view for LightGBM so feature names are preserved
    X_df = pd.DataFrame(X, columns=feature_cols)

    gkf = GroupKFold(n_splits=n_splits)
    oof_preds = np.zeros(len(y))
    fold_metrics = []

    os.makedirs(output_dir, exist_ok=True)

    for fold, (train_idx, valid_idx) in enumerate(gkf.split(X_df, y, g)):
        print(f"\n=== Fold {fold + 1}/{n_splits} ===")
        X_tr, X_va = X_df.iloc[train_idx], X_df.iloc[valid_idx]
        y_tr, y_va = y[train_idx], y[valid_idx]

        scale_pos_weight = float(np.sum(y_tr == 0) / max(np.sum(y_tr == 1), 1))
        dtrain = lgb.Dataset(X_tr, label=y_tr)
        dvalid = lgb.Dataset(X_va, label=y_va, reference=dtrain)

        params = {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbosity": -1,
            "seed": 42,
            "scale_pos_weight": scale_pos_weight,
        }

        clf = lgb.train(
            params,
            dtrain,
            num_boost_round=300,
            valid_sets=[dtrain, dvalid],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )

        preds = clf.predict(X_va, num_iteration=clf.best_iteration)
        oof_preds[valid_idx] = preds

        fold_eer, fold_thr = compute_eer(y_va, preds)
        fold_dcf, _ = compute_min_dcf(y_va, preds)
        fold_auc = float(roc_auc_score(y_va, preds)) if len(np.unique(y_va)) > 1 else 0.5
        print(f"Fold {fold + 1}: EER={fold_eer:.2%}, minDCF={fold_dcf:.4f}, AUC={fold_auc:.4f}")

        fold_metrics.append(
            {
                "fold": fold + 1,
                "eer": float(fold_eer),
                "min_dcf": float(fold_dcf),
                "auc": float(fold_auc),
                "threshold": float(fold_thr),
                "best_iteration": int(clf.best_iteration or num_boost_rounds_default),
            }
        )

        joblib.dump(clf, os.path.join(output_dir, f"spoof_detector_fold{fold + 1}.pkl"))

    overall_eer, overall_thr = compute_eer(y, oof_preds)
    overall_dcf, _ = compute_min_dcf(y, oof_preds)
    overall_auc = float(roc_auc_score(y, oof_preds)) if len(np.unique(y)) > 1 else 0.5

    print(f"\n=== OVERALL OOF ===")
    print(f"EER: {overall_eer:.2%} | minDCF: {overall_dcf:.4f} | AUC: {overall_auc:.4f} | threshold: {overall_thr:.4f}")

    metrics = {
        "oof_eer": float(overall_eer),
        "oof_min_dcf": float(overall_dcf),
        "oof_auc": float(overall_auc),
        "oof_threshold": float(overall_thr),
        "fold_metrics": fold_metrics,
        "n_folds": n_splits,
        "feature_cols": feature_cols,
        "n_train": int(len(y)),
    }

    joblib.dump(metrics, os.path.join(output_dir, "training_metrics.pkl"))
    with open(os.path.join(output_dir, "training_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    return oof_preds, metrics


def main():
    parser = argparse.ArgumentParser(description="Train LightGBM spoof detector (Track 1)")
    parser.add_argument("--train", default=None, help="Path to training features parquet")
    parser.add_argument("--dev", default=None, help="Path to dev features parquet (optional)")
    parser.add_argument("--output-dir", default=None, help="Directory for models/metrics")
    parser.add_argument("--n-splits", type=int, default=5)
    args = parser.parse_args()

    base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    meta = os.path.join(base, "asvspoof5", "data", "metadata")
    train_path = args.train or os.path.join(meta, "train_features.parquet")
    dev_path = args.dev or os.path.join(meta, "dev_features.parquet")
    output_dir = args.output_dir or os.path.join(base, "asvspoof5", "models")

    train_spoof_detector(train_path, dev_path, output_dir, n_splits=args.n_splits)


num_boost_rounds_default = 300

if __name__ == "__main__":
    main()
