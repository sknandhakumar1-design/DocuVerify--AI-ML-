# Dataset Preparation Instructions

**Do NOT commit** raw datasets to Git.

---

## 1. Primary Dataset: Find It Again! (FindItAgain) — Receipt Forgery Detection

DocuVerify uses **FindItAgain** as the primary dataset because it focuses on **real scanned receipts** (derived from SROIE) with realistic fraudulent alterations.

### License & Access
- **Academic / non-commercial research use only.**
- Obtain from the official L3i / University of La Rochelle dataset portal (or authorized mirror) and cite the original *Find It Again!* paper and SROIE benchmark.
- Place the extracted dataset at: `data/raw/FindItAgain/`.

### Supported Directory Structures (All Auto-Detected)

**Layout A — Official Split Annotation Files (Recommended)**
```text
data/raw/FindItAgain/
├── train.txt          # or train.csv (columns: image,forged  or  filename,label)
├── val.txt            # optional (if omitted, 20% stratified val carved from train)
├── test.txt           # or test.csv
├── train/             # receipt images (JPG/PNG)
├── val/               # optional
└── test/              # receipt images
```

Example CSV/TXT rows (`0`/`authentic`/`real` = authentic, `1`/`forged`/`tampered`/`fake` = tampered):
```csv
image,forged
X00016469612.png,0
X00016469620.png,1
```

**Layout B — Pre-Split Class Folders**
```text
data/raw/FindItAgain/
├── train/
│   ├── authentic/
│   └── forged/
├── val/               # optional
│   ├── authentic/
│   └── forged/
└── test/
    ├── authentic/
    └── forged/
```

**Layout C — Single Combined Folder (Auto Stratified 70 / 15 / 15 Split)**
```text
data/raw/FindItAgain/
├── authentic/         # (also accepts Au/ or real/)
└── forged/            # (also accepts Tp/ or tampered/)
```

### Training Command (Stage 3 — Run Only After Placing Dataset)
```bash
python scripts/train_all.py --module forgery --dataset finditagain \
  --data-dir data/raw/FindItAgain --epochs 30 --batch-size 16 --normalize-jpeg 95
```

Outputs generated automatically:
- `models/forgery_detector_best.pth` (best checkpoint by validation F1, with embedded metadata)
- `models/split_manifest.json` (exact reproducible train/val/test split)
- `models/evaluation_report.json` (held-out test precision, recall, F1, AUC-ROC, confusion matrix)
- `outputs/confusion_matrix.png` and `models/forgery_training.png`

---

## 2. Optional Secondary Benchmark: CASIA v2.0 (Natural Images)

Not used by default. Academic/non-commercial research only. Note that raw CASIA v2.0 has a known `.jpg` (`Au/`) vs `.tif` (`Tp/`) format bias — always use `--normalize-jpeg 95` if benchmarking on it later.

```text
data/raw/CASIA2/
├── Au/
└── Tp/
```

---

## 3. Financial Transaction Dataset (Optional — Expense Modules)

Place CSV files in `data/raw/financial/` if training `ExpenseCategorizer` or `AnomalyDetector` via `scripts/train_all.py --module expense` / `--module anomaly`.
