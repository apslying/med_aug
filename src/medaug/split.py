"""Build proc/meta.parquet: one row per image in Data_Entry_2017_v2020.csv order, with labels and
a patient-disjoint train/val/test split. Test = official test_list.txt. Train/val come from
train_val_list.txt via StratifiedGroupKFold (5 folds, fold 0 = val) grouped by patient and stratified
on "patient has >= 1 tail-class image". Also selects the LoRA training subset (train only).

Usage: python -m medaug.split
"""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from medaug.paths import EXPECTED_TAIL, LABELS, PROC, RAW, RESULTS


def load_meta():
    df = pd.read_csv(RAW / "Data_Entry_2017_v2020.csv")
    df = df.rename(columns={"Image Index": "file", "Patient ID": "patient", "Patient Age": "age",
                            "Patient Sex": "sex", "View Position": "view", "Finding Labels": "findings"})
    df = df[["file", "patient", "age", "sex", "view", "findings"]].reset_index(drop=True)
    found = df["findings"].str.split("|")
    for lab in LABELS:
        df[lab] = found.apply(lambda fs, lab=lab: lab in fs).astype(np.uint8)
    unknown = set(f for fs in found for f in fs) - set(LABELS) - {"No Finding"}
    if unknown:
        raise ValueError(f"Unexpected labels in CSV: {unknown}")
    return df


def assign_split(df, tail):
    test_files = set((RAW / "test_list.txt").read_text().split())
    trval_files = set((RAW / "train_val_list.txt").read_text().split())
    assert not test_files & trval_files, "official lists overlap"
    assert test_files | trval_files == set(df["file"]), "official lists don't cover the CSV"
    df["split"] = np.where(df["file"].isin(test_files), "test", "trainval")

    trval = df[df["split"] == "trainval"]
    has_tail = trval[tail].max(axis=1)
    patient_tail = has_tail.groupby(trval["patient"]).transform("max").values
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    _, val_idx = next(iter(sgkf.split(np.zeros(len(trval)), patient_tail, groups=trval["patient"].values)))
    val_rows = trval.index[val_idx]
    df.loc[trval.index, "split"] = "train"
    df.loc[val_rows, "split"] = "val"
    return df


def check_disjoint(df):
    pats = {s: set(df.loc[df["split"] == s, "patient"]) for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = pats[a] & pats[b]
        assert not overlap, f"patient overlap {a}/{b}: {len(overlap)}"
    return {s: len(p) for s, p in pats.items()}


def select_lora_subset(df, tail, seed=0):
    """All tail-positive train images + an equal-size random sample of other train images."""
    train = df[df["split"] == "train"]
    pos = train.index[train[tail].max(axis=1) == 1]
    rest = train.index.difference(pos)
    rng = np.random.default_rng(seed)
    other = rng.choice(rest, size=min(len(pos), len(rest)), replace=False)
    rows = np.sort(np.concatenate([pos.values, other]))
    df["lora_idx"] = -1
    df.loc[rows, "lora_idx"] = np.arange(len(rows))
    return len(pos), len(other)


def main():
    df = load_meta()
    trval_mask = ~df["file"].isin(set((RAW / "test_list.txt").read_text().split()))
    # Tail is chosen from train+val counts first (train is not defined yet), then re-checked on train.
    trval_counts = df.loc[trval_mask, LABELS].sum().sort_values()
    tail = list(trval_counts.index[:4])
    df = assign_split(df, tail)
    n_patients = check_disjoint(df)

    counts = {s: {lab: int(df.loc[df["split"] == s, lab].sum()) for lab in LABELS} for s in ("train", "val", "test")}
    n_images = {s: int((df["split"] == s).sum()) for s in ("train", "val", "test")}
    train_sorted = sorted(LABELS, key=lambda lab: counts["train"][lab])
    train_tail = train_sorted[:4]
    assert set(train_tail) == set(tail), f"tail differs between train+val {tail} and train {train_tail}"
    n_pos, n_other = select_lora_subset(df, tail)

    PROC.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROC / "meta.parquet")
    stats = {
        "tail_classes": train_tail,  # ordered rarest first
        "expected_tail": EXPECTED_TAIL,
        "tail_matches_expected": set(train_tail) == set(EXPECTED_TAIL),
        "n_images": n_images, "n_patients": n_patients, "patient_overlap": 0,
        "positives": counts,
        "train_order_rarest_first": train_sorted,
        "lora_subset": {"tail_positive": n_pos, "other": n_other},
        "split_method": "test=official test_list.txt; train/val=StratifiedGroupKFold(5, shuffle, seed 0) fold 0 "
                        "on train_val_list.txt, grouped by patient, stratified on patient-has-tail",
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "split_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: stats[k] for k in ("tail_classes", "n_images", "n_patients", "lora_subset")}, indent=2))
    for lab in train_sorted:
        print(f"{lab:20s} train {counts['train'][lab]:6d}  val {counts['val'][lab]:5d}  test {counts['test'][lab]:5d}")


if __name__ == "__main__":
    main()
