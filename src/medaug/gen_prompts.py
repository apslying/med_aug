"""Caption template (shared by LoRA training and generation) and co-occurrence-aware prompt sampling.

For each tail class we sample real positive *train* rows and copy their full label set and view
position, so synthetic images carry realistic co-occurrences instead of isolated single labels.

Usage: python -m medaug.gen_prompts  -> data/synth/prompts.parquet
"""
import argparse

import numpy as np
import pandas as pd

from medaug.paths import LABELS, PROC, SYNTH, pretty, tail_classes

# after filtering we want ~2-3x real train count, capped; we overgenerate x1.5
TARGET_AFTER_FILTER = {"Hernia": 300, "Pneumonia": 1000, "Fibrosis": 1000, "Edema": 1000}
OVERGEN = 1.5


def caption(view, labels_present, first=None):
    """'PA chest x-ray with hernia and cardiomegaly'. `first` (target class) is listed first."""
    labs = [lab for lab in LABELS if lab in labels_present]
    if first is not None:
        labs = [first] + [lab for lab in labs if lab != first]
    if not labs:
        return f"{view} chest x-ray with no finding"
    words = [pretty(lab) for lab in labs]
    body = words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]
    return f"{view} chest x-ray with {body}"


def row_caption(row):
    return caption(row["view"], [lab for lab in LABELS if row[lab] == 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    meta = pd.read_parquet(PROC / "meta.parquet")
    train = meta[meta["split"] == "train"]
    rng = np.random.default_rng(args.seed)
    recs = []
    for cls in tail_classes():
        target = TARGET_AFTER_FILTER.get(cls, 1000)
        n = int(round(target * OVERGEN))
        pos = train[train[cls] == 1]
        pick = pos.iloc[rng.integers(0, len(pos), size=n)]
        for _, r in pick.iterrows():
            present = [lab for lab in LABELS if r[lab] == 1]
            recs.append({"target_class": cls, "prompt": caption(r["view"], present),
                         "view": r["view"], "source_file": r["file"],
                         **{lab: int(r[lab]) for lab in LABELS}})
    df = pd.DataFrame(recs)
    df["seed"] = np.arange(len(df)) + 10_000 * args.seed
    SYNTH.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SYNTH / "prompts.parquet")
    print(df.groupby("target_class").size())
    print(df["prompt"].value_counts().head(15))
    print("unique prompts:", df["prompt"].nunique(), "total:", len(df))


if __name__ == "__main__":
    main()
