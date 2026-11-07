# DeepGuard AI — Datasets Specification & Preparation Guide

**Authors:** Amine Genin & Aymane Bensaadoun (Group 9)

---

## 1. Supported Research Datasets

### A. FaceForensics++ (Image & Video Deepfake Detection)
- **Official Source:** https://github.com/ondyari/FaceForensics
- **Access:** Submit the FaceForensics++ research agreement form to receive the official download script.
- **Placement:** Place downloaded videos or extracted frames in `datasets/raw/image/{real,fake}/` or `datasets/raw/video/{real,fake}/`.

### B. Deepfake Detection Challenge — DFDC (Video Deepfake Detection)
- **Official Source:** https://ai.meta.com/datasets/dfdc/
- **Placement:** Place `real` and `fake` video clips in `datasets/raw/video/{real,fake}/`.

### C. ASVspoof 2019 / 2021 (Synthetic Voice Detection)
- **Official Source:** https://www.asvspoof.org/
- **Placement:** Place bonafide (`real`) and spoofed (`fake`) audio recordings (`.flac`, `.wav`, `.mp3`) in `datasets/processed/audio/{train,val,test}/{real,fake}/`.

---

## 2. Expected Processed Directory Structure

```text
datasets/
├── raw/                         # Raw downloaded videos/audio (Git-ignored)
└── processed/                   # Identity-disjoint splits prepared for training
    ├── image/
    │   ├── train/
    │   │   ├── real/
    │   │   └── fake/
    │   ├── val/
    │   │   ├── real/
    │   │   └── fake/
    │   └── test/
    │       ├── real/
    │       └── fake/
    ├── video/
    │   ├── train/{real,fake}/
    │   ├── val/{real,fake}/
    │   └── test/{real,fake}/
    └── audio/
        ├── train/{real,fake}/
        ├── val/{real,fake}/
        └── test/{real,fake}/
```

---

## 3. Dataset Preparation Script

Run `scripts/prepare_datasets.py`:

```powershell
$env:PYTHONPATH = "."
python scripts/prepare_datasets.py --modality all
```

This script performs:
1. Video frame extraction via OpenCV (`extract_video_frames`).
2. Face localization and cropping (`detect_and_extract_face`).
3. Identity-disjoint splitting (`split_by_identity`: 70% train, 15% val, 15% test) ensuring zero speaker/actor overlap across splits.
4. Label validation and statistics output (`dataset_stats.json`).

