"""Build website/index.html (blog post) from results/*.json and figures/. Every number is read, not typed.

Usage: PYTHONPATH=src python website/build.py
Copies figure PNGs into website/assets/. After the final build, edit index.html by hand freely.
"""
import json
import shutil
from pathlib import Path

from medaug.paths import FIGURES, RESULTS, pretty, tail_classes

WEB = Path(__file__).resolve().parent
ASSETS = WEB / "assets"
RUNS = [("run1_raw", "1 · BCE, no augmentation"), ("run2_aug", "2 · BCE + augmentation"),
        ("run3_imb", "3 · weighted BCE + augmentation"), ("run4_ours", "4 · weighted BCE + aug. + synthetic (ours)"),
        ("run5_bce_syn", "5 · BCE + aug. + synthetic"),
        ("run4b_calib", "4b · as 4, dedup threshold calibrated on real images (post-hoc)")]
FIGS = ["class_freq", "tail_ap", "sens95", "sample_grid", "filter_hist", "calibration", "lora_grid_step2000"]


def load(name):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def fig(name, caption):
    if not (ASSETS / f"{name}.png").exists():
        return f"<p class='note'>[figure {name} not generated yet]</p>"
    return f"<figure><img src='assets/{name}.png' alt='{caption}' loading='lazy'><figcaption>{caption}</figcaption></figure>"


def results_table():
    tail = tail_classes()
    head = ("<tr><th>Run</th><th>Macro PR-AUC</th><th>Tail-4 PR-AUC</th><th>Macro AUROC</th>"
            "<th>Tail sens. @95% spec.</th><th>ECE</th></tr>")
    rows = []
    for run, name in RUNS:
        r = load(f"{run}.json")
        if not r:
            continue
        b = r["bootstrap"]
        sens = sum(r["sens_at_95spec"][c]["test_sens"] for c in tail) / len(tail)
        cls = " class='ours'" if run == "run4_ours" else ""
        rows.append(f"<tr{cls}><td>{name}</td>"
                    f"<td>{r['macro_ap']:.3f} <span class='ci'>[{b['macro_ap_ci95'][0]:.3f}, {b['macro_ap_ci95'][1]:.3f}]</span></td>"
                    f"<td>{r['tail4_ap']:.3f} <span class='ci'>[{b['tail4_ap_ci95'][0]:.3f}, {b['tail4_ap_ci95'][1]:.3f}]</span></td>"
                    f"<td>{r['macro_auroc']:.3f}</td><td>{sens:.3f}</td><td>{r['macro_ece']:.3f}</td></tr>")
    return f"<div class='table-wrap'><table>{head}{''.join(rows)}</table></div>"


def comparison_sentence():
    c = load("compare_run4_ours_vs_run3_imb.json")
    if not c:
        return "<p class='note'>[run 4 vs run 3 comparison pending]</p>"
    lo, hi = c["tail4_ap_diff_ci95"]
    verdict = ("The interval excludes zero, so the difference is statistically significant at this level."
               if c["tail4_ap_significant"] else
               "The interval includes zero, so we cannot claim a difference: there is no significant effect.")
    return (f"<p>Adding synthetic images to the weighted-BCE baseline changes tail-4 PR-AUC by "
            f"<strong>{c['tail4_ap_diff']:+.3f}</strong> (95% paired patient-bootstrap interval "
            f"[{lo:+.3f}, {hi:+.3f}]). {verdict} Macro PR-AUC over all 14 classes changes by "
            f"{c['macro_ap_diff']:+.3f} [{c['macro_ap_diff_ci95'][0]:+.3f}, {c['macro_ap_diff_ci95'][1]:+.3f}].</p>")


def filter_paragraph():
    f = load("filter_stats.json")
    if not f:
        return "<p class='note'>[filter statistics pending]</p>"
    items = "".join(f"<li>{pretty(c)}: {v['kept_after_dedup']:,} kept of {v['generated']:,} generated "
                    f"({v['pass_fidelity']:,} passed fidelity)</li>" for c, v in f["per_class"].items())
    return f"<ul>{items}</ul>"


def gifs():
    cells = []
    for c in tail_classes():
        if (ASSETS / f"denoise_{c}.gif").exists():
            cells.append(f"<figure><img src='assets/denoise_{c}.gif' alt='denoising {pretty(c)}'>"
                         f"<figcaption>{pretty(c)}</figcaption></figure>")
    return f"<div class='gifs'>{''.join(cells)}</div>" if cells else "<p class='note'>[GIFs pending]</p>"


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name in FIGS:
        src = FIGURES / f"{name}.png"
        if src.exists():
            shutil.copy(src, ASSETS / f"{name}.png")
    st = load("split_stats.json")
    tr = st["positives"]["train"]
    n = st["n_images"]
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Synthetic X-rays for Rare Findings</title>
<link rel="stylesheet" href="style.css">
</head>
<body>
<main>
<h1>Can synthetic chest X-rays help a classifier on the rarest findings?</h1>
<div class="byline">Hengyi Wu · Texas A&amp;M University · course project, fall 2026</div>
<div class="links"><a href="report.pdf">Report (PDF)</a><a href="slides.pdf">Slides (PDF)</a><a href="slides.pptx">Slides (PPTX)</a><a href="REPO_URL">Code</a></div>

<div class="tldr">We fine-tuned Stable Diffusion on NIH chest X-rays, generated images of the four rarest findings,
filtered them with BiomedCLIP, and added them to a classifier that already uses a reweighted loss.
Every number below is measured on the official test list with patient-level bootstrap intervals.</div>

<h2>The problem</h2>
<p>NIH ChestX-ray14 has 14 findings with very different frequencies. In our patient-disjoint training split
(n = {n['train']:,} images), {pretty('Infiltration')} has {tr['Infiltration']:,} positive images and hernia has
{tr['Hernia']:,}. The four rarest findings ({', '.join(pretty(c) for c in tail_classes())}) are the ones a classifier
handles worst. A weighted loss makes each rare example count more, but the model still sees the same few images.
We asked whether new, generated images of those findings add something the weighted loss does not.</p>
{fig('class_freq', 'Positive training images per finding (log scale). Orange: the four tail findings.')}

<h2>How it works</h2>
<p><strong>Split.</strong> The official test list ({n['test']:,} images) is never touched. The remaining images are split
into train and validation by patient, so no person appears in two splits.</p>
<p><strong>Generator.</strong> A rank-16 LoRA adapts Stable Diffusion v1.5 to {st['lora_subset']['tail_positive']:,}
tail-positive and {st['lora_subset']['other']:,} other training images, captioned like
<code>PA chest x-ray with hernia and cardiomegaly</code>.</p>
<p><strong>Prompts.</strong> Each synthetic image copies the full label set and view of a real training image, so
co-occurring findings stay realistic. The synthetic image inherits that label set.</p>
<p><strong>Filter.</strong> BiomedCLIP scores each image by how much closer it is to "chest x-ray showing &lt;finding&gt;"
than to "normal chest x-ray". The threshold is set so that 85% of real validation positives would pass. Near-duplicates
are removed.</p>
<p><strong>Classifier.</strong> DenseNet-121, the same recipe for every run; only the loss and the training data change.</p>

<h2>Demo</h2>
<h3>Denoising, step by step</h3>
{gifs()}
<p class="note">Each frame decodes the latent after one of 25 DPM-Solver++ steps, prompt "PA chest x-ray with &lt;finding&gt;".</p>
<h3>Real vs. synthetic</h3>
{fig('sample_grid', 'Left: real training images. Right: filtered synthetic images. Rows: tail findings.')}
<h3>Live demo recording</h3>
<figure><video controls preload="none" src="assets/demo.mp4"></video>
<figcaption>Screen recording of <code>demo/demo.py</code>: generate four images from a prompt, then classify real test images.</figcaption></figure>

<h2>What the filter kept</h2>
{filter_paragraph()}
{fig('filter_hist', 'BiomedCLIP score for real validation positives and synthetic images; vertical line: threshold.')}

<h2>Results</h2>
{results_table()}
<p class="note">PR-AUC = average precision. Brackets: 95% interval from 1,000 patient-level bootstrap resamples of the
test set. Sensitivity uses a threshold fixed on validation at 95% specificity.</p>
{comparison_sentence()}
{fig('tail_ap', 'Test PR-AUC per tail finding with 95% bootstrap intervals.')}
{fig('sens95', 'Test sensitivity at the validation-locked 95%-specificity threshold.')}
{fig('calibration', 'Reliability of predicted probabilities for the tail findings.')}

<h2>Limitations</h2>
<ul>
<li>ChestX-ray14 labels were mined from report text and are noisy.</li>
<li>A synthetic image's label is its prompt's label; no radiologist checked them.</li>
<li>With equal random seeds, the generator produced nearly the same image for different finding prompts: it learned
the NIH image style far better than the findings. The filter is what enforces class content.</li>
<li>One training seed per run. The generator is general-domain Stable Diffusion with LoRA, not a model pretrained on X-rays.</li>
</ul>
</main>
</body>
</html>
"""
    (WEB / "index.html").write_text(html)
    size = sum(p.stat().st_size for p in WEB.rglob("*") if p.is_file())
    print(f"wrote {WEB / 'index.html'}; website total {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
