"""Every file location in one place. Run all commands from the project root."""
from pathlib import Path

RAW_CNR_EXT = Path("data/raw/cnr_ext")

MANIFESTS = Path("data/manifests")
MANIFEST = MANIFESTS / "cnr_ext.csv"                 # made by data/manifest.py
SPLIT = MANIFESTS / "cnr_ext_split.csv"              # made by data/split.py
FINAL = MANIFESTS / "cnr_ext_final.csv"              # made by data/quality.py
CORRECTIONS = MANIFESTS / "label_corrections.csv"    # written by hand
BLIND_LABELS = MANIFESTS / "blind_labels.csv"        # made by audit/blind_label.py
UNSURE_NOTES = MANIFESTS / "unsure_notes.csv"        # filled in by hand

REPORTS = Path("reports")
SPLIT_REPORTS = REPORTS / "split"
QUALITY_REPORTS = REPORTS / "quality"
AUDIT_REPORTS = REPORTS / "audit"
PREPROCESSING_REPORTS = REPORTS / "preprocessing"
BASELINE_REPORTS = REPORTS / "baselines"
PRETRAINED_REPORTS = REPORTS / "pretrained"