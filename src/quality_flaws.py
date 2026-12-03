"""Shared loader for the official VizWiz Image Quality Issues annotations.

Source (official, current release):
    https://vizwiz.org/tasks-and-datasets/image-quality-issues/
    download file: VizWiz_quality_issues_train_val_test.csv

IMPORTANT format notes (verified 2026-07 against the local dataset):
  * The CSV stores ONE ROW PER CROWD WORKER (out of five workers) per image, so
    each image appears ~5 times. We aggregate the per-worker 0/1 votes.
  * Image file names in the CSV use a re-numbered scheme and a `v2`/`test`/`val`/
    `train` prefix; the numeric id is offset from the local VizWiz-VQA image ids:
        TEST  -> csv id - 20000  == local VizWiz_test_<id>.jpg  (fully matches, 7993 imgs)
        VAL   -> csv id - 28000  == local VizWiz_val_<id>.jpg    (matches 3723 of local 7750)
        TRAIN -> csv id (no offset) == local VizWiz_train_<id>.jpg
    We apply these offsets so labels align with the images actually used for
    training/evaluation.
  * Flaw columns: NON, BLR, BRT, DRK, OBS, FRM, ROT, OTH (0/1 per worker vote).
    NON = "no flaw of this type" (structural, not damage); FRM = framing (near
    universal, not damage). For "genuine degradation" we use BLR/BRT/DRK/OBS/ROT/OTH.
"""
import csv
import os
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "VizWiz-VQA" / "raw" / "image_quality_annotations" \
    / "VizWiz_quality_issues_train_val_test.csv"

FLAW_KEYS = ["NON", "BLR", "BRT", "DRK", "OBS", "FRM", "ROT", "OTH"]
# Genuine degradation types (exclude NON and FRM, which are structural/not damage).
DEGRADATION_KEYS = ["BLR", "BRT", "DRK", "OBS", "ROT", "OTH"]
# 7 quality-flaw types VizWiz officially annotates as image-quality issues
# (incl FRM/framing, excl NON "no flaw"). This is the paper Table 1 "any quality
# flaw" set (canonical headline = 92.26%).
QUALITY_FLAW_KEYS = ["BLR", "BRT", "DRK", "OBS", "FRM", "ROT", "OTH"]

_SPLIT_OFFSET = {"TEST": 20000, "VAL": 28000, "TRAIN": 0}


def _local_stem(split: str, csv_img: str) -> str:
    """Map a CSV image name to the local VizWiz-VQA file stem (no extension)."""
    m = re.search(r"(\d+)\.jpg$", csv_img)
    if not m:
        return None
    num = int(m.group(1)) - _SPLIT_OFFSET.get(split, 0)
    prefix = {"TEST": "VizWiz_test", "VAL": "VizWiz_val", "TRAIN": "VizWiz_train"}[split]
    return f"{prefix}_{num:08d}"


def load_flaw_map(split: str, local_img_root: str = None):
    """Aggregate crowd-worker flaw votes for a split into a {stem: {flaw: votes}} map.

    Args:
        split: one of 'TEST', 'VAL', 'TRAIN'.
        local_img_root: optional dir of local images; if given, only stems that
            actually exist on disk are returned (drops unmatched re-numbered ids).
    Returns:
        dict stem -> dict flaw_key -> int (number of workers voting >0, range 0..5).
    """
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing quality CSV: {CSV_PATH}")
    agg = defaultdict(lambda: defaultdict(int))
    with open(CSV_PATH, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["SPLIT"] != split:
                continue
            stem = _local_stem(split, row["IMG"])
            if stem is None:
                continue
            for k in FLAW_KEYS:
                try:
                    if int(row.get(k, 0)) > 0:
                        agg[stem][k] += 1
                except ValueError:
                    pass

    if local_img_root is not None:
        exist = set(os.listdir(local_img_root))
        agg = {s: v for s, v in agg.items() if f"{s}.jpg" in exist}

    return dict(agg)


def contamination_stats(split: str = "TEST", local_img_root: str = None):
    """Compute baseline-contamination summary for a split.

    Returns dict with n_images, plus two 'any-flaw' prevalence measures:
      * pct_any_quality_flaw : >=1 of the 7 official quality-flaw types
                               (INCL FRM/framing)  -> paper Table 1 headline (92.26%)
      * pct_any_degradation  : >=1 of the genuine-degradation types
                               (EXCL FRM)          -> 81.25% (kept for reference)
    and per-key pct_/mean_votes_ for every FLAW_KEYS entry (incl FRM and NON).
    """
    flaw_map = load_flaw_map(split, local_img_root)
    n = len(flaw_map)
    any_deg = 0
    any_flaw = 0
    per = {k: {"count": 0, "votes": 0} for k in FLAW_KEYS}
    for stem, flaws in flaw_map.items():
        has_deg = False
        has_flaw = False
        for k in FLAW_KEYS:
            v = flaws.get(k, 0)
            if v > 0:
                per[k]["count"] += 1
                per[k]["votes"] += v
                if k in DEGRADATION_KEYS:
                    has_deg = True
                if k in QUALITY_FLAW_KEYS:
                    has_flaw = True
        if has_deg:
            any_deg += 1
        if has_flaw:
            any_flaw += 1
    out = {
        "n_images": n,
        "pct_any_degradation": 100.0 * any_deg / n if n else 0.0,
        "pct_any_quality_flaw": 100.0 * any_flaw / n if n else 0.0,
    }
    for k in FLAW_KEYS:
        c = per[k]["count"]
        out[f"pct_{k}"] = 100.0 * c / n if n else 0.0
        out[f"mean_votes_{k}"] = per[k]["votes"] / c if c else 0.0
    return out
