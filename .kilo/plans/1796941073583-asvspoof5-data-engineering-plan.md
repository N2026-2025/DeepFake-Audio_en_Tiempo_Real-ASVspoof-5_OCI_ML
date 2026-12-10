# ASVspoof 5 Data Engineering Project Plan

**Goal:** Build a reproducible data pipeline for the ASVspoof 5 dataset (speech deepfake & spoofing detection) enabling training, development, and evaluation under both Track 1 (bonafide/spoof) and Track 2 (spoofing-robust ASV) conditions.

## Dataset Summary (from Zenodo 14498691)

- **~105 GB** of 16 kHz FLAC audio across three partitions
- **Training** (`flac_T_*.tar`): 182,357 utterances, 400 speakers, attacks A01-A08
- **Development** (`flac_D_*.tar`): 142,134 utterances, 785 speakers, attacks A09-A16 + A18 (Malafide on A17), A19 (MaryTTS)
- **Evaluation** (`flac_E_*.tar`): 681,872 utterances, attacks A17-A32 + adversarial (A27-Malacopula on A26, A30-Malafide+Malacopula on A17)
- **Protocols** (`ASVspoof5_protocols.tar.gz`): TSV trials, enrollment lists, codec config
- **License:** ODC-By 1.0; CC-BY 4.0 for bona fide data

## Constraints & Requirements

| Aspect | Requirement |
|---|---|
| **Speaker disjointness** | Train/dev/eval speakers must be strictly disjoint (per README: "speakers in challenge training, development, and evaluation sets are disjoint") |
| **Track 1 protocol** | `ASVspoof5.train.tsv` (5 cols: SPEAKER_ID, FLAC_FILE_NAME, SPEAKER_GENDER, CODEC, CODEC_Q, CODEC_SEED, ATTACK_TAG, ATTACK_LABEL, KEY, TMP) |
| **Track 1 metadata** | `ASVspoof5.dev.track_1.tsv` + `ASVspoof5.eval.track_1.tsv` |
| **Track 2 protocol** | `ASVspoof5.dev.trial.txt`, `ASVspoof5.dev.enroll.txt`, `ASVspoof5.eval.trial.txt`, `ASVspoof5.eval.enroll.txt` |
| **Closed condition** | Training partition + Voxceleb2 only; no LibriLight/MLS/MUSAN overlap |
| **Output format** | Parquet (`*.parquet`) + JSON metadata; HF Dataset compatibility optional |
| **Checksum validation** | MD5 per README stats table; fail if mismatch |

## Project Structure (proposed)

```
asvspoof5/
├─ data/
│  ├─ raw/                # Extracted tar directories: flac_T, flac_D, flac_E_eval
│  ├─ protocols/          # Extracted ASVspoof5_protocols.tar.gz files
│  └─ metadata/           # Processed CSV/JSON artifacts
├─ features/              # Extracted log-Mel spectrograms (optional)
├─ scripts/
│  ├─ extract_tars.py     # Tar extraction + MD5 validation
│  ├─ parse_protocols.py  # Protocol TSV/trial parsing
│  ├─ build_metadata.py   # Speaker/attack/codec metadata enrichment
│  └─ extract_features.py # Log-Mel feature extraction (16kHz → 80-dim)
├─ .kilo/
│  └─ plans/
│     └─ 1796941073583-asvspoof5-data-engineering-plan.md
└─ tests/
   ├─ test_extract_tars.py
   ├─ test_parse_protocols.py
   └─ test_build_metadata.py
```

## Key Decisions (resolved)

1. **Output format:** Parquet records with nested JSON metadata column. Each row = one utterance, columns: `speaker_id`, `flac_path`, `gender`, `attack_tag`, `attack_label`, `key`, `codec`, `codec_q`, `codec_seed`, `set_type` (train/dev/eval), `audio_hash_md5`. Enables efficient filtering and HF `Dataset.from_parquet()`.

2. **Feature extraction:** Separate script; default produces 80-dim log-Mel spectrograms (25 ms Hann window, 10 ms hop, 0-8 kHz) saved as NumPy `.npy` alongside a `features.parquet` manifest. Optional `torch` compat via `AudioDataset` class.

3. **Train/dev/eval splitting:** Hard-enforced by `set_type` column derived from protocol files. No random shuffling that violates speaker disjointness. `dev.track_1.tsv` used for Track 1 validation; `dev.trial.txt` + `dev.enroll.txt` for Track 2.

4. **Codec configuration:** `ASVspoof5.codec.config.csv` parsed to map `CODEC` token (e.g., `C01`) to bitrate/quality. Added as metadata column; optional one-hot encoding for model conditioning.

5. **Augmentations (closed condition):** Optional pipeline for speed perturbation, noise mixing (MUSAN subset excluded per license), and random codec compression simulation. Run-time flag `--augment` controls inclusion.

## Open Questions / To-Resolve

- **Q:** Should the pipeline download from Zenodo automatically, or expect pre-extracted tars? 
  - **A:** Expect pre-extracted tars in `data/raw/`. A `download.sh` wrapper can be added later but is out of scope for initial build.
- **Q:** Include Voxceleb2 integration for Track 2 SASV training? 
  - **A:** Deferred to v2. Initial build focuses on ASVspoof 5 data only; Voxceleb2 can be added as external data source.
- **Q:** Desired sample rate for features? 
  - **A:** 16 kHz is fixed per dataset; all audio already at 16 kHz FLAC.

## Validation Plan

| Step | Test |
|---|---|
| 1 | `python -m scripts.extract_tars --verify_md5` → all checksums match README stats |
| 2 | `python -m scripts.parse_protocols --check_speaker_disjointness` → no speaker across train/dev/eval |
| 3 | `python -m scripts.build_metadata --output data/metadata/` → parquet files with correct column schemas |
| 4 | `python -m pytest tests/` → 100% pass |
| 5 | Spot-check: open a random utterance, verify `flac_info` sample rate = 16000, `attack_label` in {A01..A32, bonafide} |

## Next Steps (implementation-ready)

1. Create `scripts/extract_tars.py` with tar extraction, MD5 validation, and progress logging.
2. Create `scripts/parse_protocols.py` parsing all 7 protocol files, outputting unified metadata DataFrame.
3. Create `scripts/build_metadata.py` producing `train.parquet`, `dev.parquet`, `eval.parquet` with schema described above.
4. Add minimal test suite in `tests/` covering each script.
5. Run full pipeline against extracted dataset and verify output sizes match expected counts (182357 train, 142134 dev, 681872 eval).