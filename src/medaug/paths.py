"""Shared paths and label definitions."""
from pathlib import Path

SCRATCH = Path("/scratch/user/hw987")
DATA = SCRATCH / "data" / "med_aug"
RAW = DATA / "raw"
PROC = DATA / "proc"
SYNTH = DATA / "synth"
RUNS = SCRATCH / "runs" / "med_aug"
REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
FIGURES = REPO / "figures"

LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
    "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
]
# Expected rarest-4 per plan.md; split.py verifies against train counts and writes the true tail to
# results/split_stats.json ("tail_classes"), which every downstream script reads via tail_classes().
EXPECTED_TAIL = ["Hernia", "Pneumonia", "Fibrosis", "Edema"]

N_IMAGES = 112120
IMG_SIZE = 256
LORA_SIZE = 512


def tail_classes():
    import json
    stats = RESULTS / "split_stats.json"
    if stats.exists():
        return json.loads(stats.read_text())["tail_classes"]
    return EXPECTED_TAIL


def pretty(label):
    return label.replace("_", " ").lower()
