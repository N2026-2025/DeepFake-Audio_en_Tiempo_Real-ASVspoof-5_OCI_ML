# ASVspoof 5 Data Engineering Pipeline

Reproducible data pipeline for the **ASVspoof 5** challenge dataset (speech deepfake & spoofing detection).

## Overview

This project provides a complete data engineering pipeline for the ASVspoof 5 dataset (~105 GB of 16 kHz FLAC audio) from Zenodo [14498691](https://zenodo.org/records/14498691). The pipeline handles extraction, protocol parsing, metadata enrichment, and outputs analysis-ready Parquet files for both Track 1 (bonafide/spoof detection) and Track 2 (spoofing-robust ASV).

## Dataset Structure

| Partition | Speakers | Utterances | Attacks | Files |
|-----------|----------|------------|---------|-------|
| Training (`flac_T_*`) | 400 | 182,357 | A01–A08 | 5 tar |
| Development (`flac_D_*`) | 785 | 142,134 | A09–A16, A18–A19 | 3 tar |
| Evaluation (`flac_E_*`) | 737 | 681,872 | A17–A32 (incl. adversarial) | 10 tar |

**License:** ODC-By 1.0 (dataset), CC-BY 4.0 (bona fide data).

## Pipeline Components

```
asvspoof5/
├── scripts/
│   ├── extract_tars.py       # Validate MD5 checksums + extract tar files
│   ├── parse_protocols.py    # Parse 8 protocol files into unified metadata
│   └── build_metadata.py     # Enrich with FLAC paths, codec info, audio hashes
├── data/
│   ├── raw/                  # Place extracted tar files here (105 GB)
│   ├── protocols/            # Extracted protocol files
│   └── metadata/             # Generated Parquet + JSON artifacts
├── tests/                    # 50 unit/integration tests
└── .kilo/plans/              # Project plan
```

## Quick Start

### 1. Download & Extract Dataset

```bash
# Place all 18 tar files in data/raw/
# Training: flac_T_aa.tar ... flac_T_ae.tar
# Development: flac_D_aa.tar ... flac_D_ac.tar
# Evaluation: flac_E_aa.tar ... flac_E_aj.tar

# Validate checksums and extract
python -m asvspoof5.scripts.extract_tars
```

This verifies MD5 hashes against the official README stats table and extracts to:
- `data/raw/flac_T/`
- `data/raw/flac_D/`
- `data/raw/flac_E_eval/`

### 2. Parse Protocol Files

```bash
# Extract ASVspoof5_protocols.tar.gz to data/protocols/ first
# Then parse all 8 protocol files
python -m asvspoof5.scripts.parse_protocols
```

Outputs to `data/metadata/`:
- `protocol_metadata.parquet` — unified 2.1M rows
- `set_train.parquet`, `set_dev.parquet`, `set_eval.parquet`
- `track1_train.parquet`, `track1_dev.parquet`, `track1_eval.parquet`
- `track2_trials.parquet`, `track2_enroll.parquet`
- `codec_config.json`

### 3. Build Final Metadata

```bash
python -m asvspoof5.scripts.build_metadata
```

Outputs analysis-ready Parquet files:
- `data/metadata/train.parquet` (182,357 rows)
- `data/metadata/dev.parquet` (424,590 rows)
- `data/metadata/eval.parquet` (1,516,408 rows)
- `data/metadata/statistics.json`

### 4. Run Tests

```bash
python -m pytest asvspoof5/tests/ -v
# 50 tests pass (extract_tars: 23, parse_protocols: 16, build_metadata: 11)
```

## Output Schema

Each row in `train.parquet` / `dev.parquet` / `eval.parquet`:

| Column | Type | Description |
|--------|------|-------------|
| `speaker_id` | string | Speaker identifier (T_*, D_*, E_*) |
| `flac_path` | string | Absolute path to .flac file |
| `flac_file_name` | string | Base filename without extension |
| `flac_exists` | bool | Whether file exists on disk |
| `gender` | string | "F" or "M" |
| `attack_tag` | string | Attacker adaptation condition (AC1–AC3) |
| `attack_label` | string | Attack ID (A01–A32) or "bonafide" |
| `key` | string | Track 1 key: "spoof" / "bonafide" |
| `codec` | string | Codec token (C01–C11) or None |
| `codec_q` | string | Quality factor or None |
| `codec_seed` | string | Source utterance ID if compressed |
| `set_type` | string | "train" / "dev" / "eval" |
| `track` | int | 1 (bonafide/spoof) or 2 (SASV) |
| `asv_key` | string | Track 2 ASV key: "target"/"nontarget"/"spoof" |
| `codec_info` | string | JSON with codec, quality, bitrate |
| `audio_md5` | string | MD5 hash of FLAC file (if exists) |

## Statistics (`statistics.json`)

```json
{
  "total_rows": 2123355,
  "by_set_type": {"eval": 1516408, "dev": 424590, "train": 182357},
  "by_track": {"1": 1004081, "2": 1119274},
  "by_key": {"bonafide": 517900, "spoof": 486181},
  "by_attack_label": {"A01": ..., "A02": ..., "bonafide": ...},
  "by_asv_key": {"target": ..., "nontarget": ..., "spoof": ...},
  "speakers_by_set": {"train": 400, "dev": 785, "eval": 737},
  "codec_configs": {...}
}
```

## Track 1 vs Track 2 Usage

### Track 1: Bonafide/Spade Detection (Standalone CM)
- Use `track1_train.parquet` for training
- Use `track1_dev.parquet` for validation
- Primary metric: **minDCF** (Cmiss=1, Cfa=10, πspf=0.05, β≈1.90)
- Secondary: EER, actDCF, Cllr

### Track 2: Spoofing-Robust ASV (SASV)
- Train: ASVspoof 5 training partition + VoxCeleb2
- Use `track2_trials.parquet` + `track2_enroll.parquet` for dev/eval
- Primary metric: **min a-DCF**
- Secondary: min t-DCF, t-EER

## Closed Condition Compliance

- Speaker disjointness enforced: no speaker overlap across train/dev/eval
- Training uses only ASVspoof 5 training partition
- No LibriLight / MLS English / MUSAN speech subset (prohibited per eval plan)
- Codec config parsed from official `ASVspoof5.codec.config.csv`

## Requirements

- Python 3.10+
- pandas, pyarrow, numpy, soundfile, scipy
- ~150 GB free disk space for full extraction + outputs

```bash
pip install pandas pyarrow numpy soundfile scipy pytest
```

## Project Structure

```
DeepFake-Audio-Project-6/
├── .gitignore
├── .kilo/plans/1796941073583-asvspoof5-data-engineering-plan.md
├── asvspoof5/
│   ├── .gitignore
│   ├── data/
│   │   ├── metadata/          # Generated artifacts
│   │   ├── protocols/         # Extracted from ASVspoof5_protocols.tar.gz
│   │   └── raw/              # Place tar files here (gitignored)
│   ├── scripts/
│   │   ├── extract_tars.py
│   │   ├── parse_protocols.py
│   │   └── build_metadata.py
│   └── tests/
│       ├── test_extract_tars.py
│       ├── test_parse_protocols.py
│       └── test_build_metadata.py
└── README.md
```

## References

- [ASVspoof 5 Evaluation Plan](https://www.asvspoof.org/file/ASVspoof5___Evaluation_Plan_Phase2.pdf)
- [ASVspoof 5 Paper (arXiv:2502.08857)](https://arxiv.org/abs/2502.08857)
- [ASVspoof 5 Workshop 2024 Proceedings](https://www.isca-archive.org/asvspoof_2024/index.html)
- Zenodo: [10.5281/zenodo.14498691](https://doi.org/10.5281/zenodo.14498691)

## License

Pipeline code: MIT License.  
Dataset: ODC-By 1.0 (CC-BY 4.0 for bona fide portions).