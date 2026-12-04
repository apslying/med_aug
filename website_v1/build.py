"""Build website_v1/index.html (original blog-post site, kept as a backup) from results/*.json and figures/. Every number is read, not typed.

Usage: PYTHONPATH=src python website_v1/build.py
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
FIGS = ["class_freq", "tail_ap", "sens95", "sample_grid", "filter_hist", "calibration", "lora_grid_step2000",
        "base_vs_lora_grid"]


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
               "The interval includes zero, so for this training seed we cannot claim a difference.")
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


def filter_explainer():
    d, fc = load("filter_diag.json"), load("filter_stats_calib.json")
    if not (d and fc):
        return ""
    rr, ss, sr = d["real_real_other_patient"], d["syn_syn_all"], d["syn_to_real_train"]
    return (f"<p>Two things removed most images. First, for pneumonia, fibrosis and edema the synthetic images score far "
            f"below real positives (histogram below): the generator reproduces the look of NIH films but not the findings. "
            f"Second, the near-duplicate rule was too strict for chest X-rays: two real training images from "
            f"<em>different</em> patients have a median similarity of {rr['q50']:.3f} in BiomedCLIP space, and "
            f"{100 * rr['frac_gt_0.95']:.0f}% of them exceed the 0.95 cut-off. Synthetic images are more alike still "
            f"(median {ss['q50']:.3f}), but they are not copies of training images: their closest real image is at most "
            f"{sr['q99']:.3f} similar (99th percentile), less than the {rr['q95']:.3f} between different real patients.</p>"
            f"<p>As a check, we re-ran the filter with the cut-off set to {fc['dedup_cos']} (the 95th percentile between "
            f"real patients). That keeps {fc['n_kept_total']:,} images; the result is run 4b below.</p>")


def run4b_sentence():
    c = load("compare_run4b_calib_vs_run3_imb.json")
    if not c:
        return ""
    lo, hi = c["tail4_ap_diff_ci95"]
    return (f"<p>With the looser cut-off (run 4b, chosen from training data before any synthetic-data run had a test result), the "
            f"change is {c['tail4_ap_diff']:+.3f} [{lo:+.3f}, {hi:+.3f}] for seed 0. The next section shows why a single seed is "
            f"not enough to decide.</p>")


def seed_section():
    d = load("seed_summary.json")
    if not d:
        return ""
    import numpy as np
    e = d["effects"]["run4b_calib_minus_run3_imb"]["tail4_ap"]
    e4 = d["effects"]["run4_ours_minus_run3_imb"]["tail4_ap"]
    b = d["baseline_seed_spread"]["tail4_ap"]
    rows = []
    for run, label in (("run3_imb", "3 · weighted BCE + aug."), ("run4_ours", "4 · + filtered synthetic"),
                       ("run4b_calib", "4b · + filtered, calibrated dedup")):
        vals = [d["per_run"].get(f"{run}_s{s}", {}).get("tail4_ap") for s in d["seeds"]]
        got = [v for v in vals if v is not None]
        cells = "".join(f"<td>{v:.3f}</td>" if v is not None else "<td>–</td>" for v in vals)
        ms = f"{np.mean(got):.3f} ± {np.std(got, ddof=1):.3f}" if len(got) > 1 else "–"
        rows.append(f"<tr><td>{label}</td>{cells}<td>{ms}</td></tr>")
    head = "<tr><th>Run</th>" + "".join(f"<th>seed {s}</th>" for s in d["seeds"]) + "<th>mean ± SD</th></tr>"
    ci = f"[{e['t_ci95'][0]:+.3f}, {e['t_ci95'][1]:+.3f}]" if "t_ci95" in e else "n/a"
    return (f"<h3>One seed is not enough</h3>"
            f"<p>The intervals above resample test patients, but they ignore the randomness of training. Re-training the "
            f"same baseline with {len(b['values'])} seeds moved its tail-4 PR-AUC by up to {b['range']:.3f}, as much as "
            f"the effect we were looking for. So we trained the key runs with four seeds and compared them seed by seed.</p>"
            f"<div class='table-wrap'><table>{head}{''.join(rows)}</table></div>"
            f"<p>Run 4 minus run 3, per seed: {', '.join(f'{v:+.3f}' for v in e4['per_seed'])}; mean {e4['mean']:+.3f}, "
            f"95% interval over seeds [{e4['t_ci95'][0]:+.3f}, {e4['t_ci95'][1]:+.3f}]. "
            f"Run 4b minus run 3: {', '.join(f'{v:+.3f}' for v in e['per_seed'])}; mean {e['mean']:+.3f}, interval {ci}. "
            f"Run 4b's seed 1 on its own would have looked like a significant gain; averaged over seeds, both intervals "
            f"include zero. <strong>We find no reliable benefit from the synthetic images.</strong></p>")


def ablation_section():
    """Ablations 2-3: amount of synthetic data and base SD vs LoRA (seed-level, from seed_summary.json)."""
    d, fb, fl = load("seed_summary.json"), load("filter_stats_base_calib.json"), load("filter_stats_calib.json")
    if not d or "config_stats" not in d:
        return ""
    import sys
    sys.path.insert(0, str(WEB.parent / "report"))
    from make_tables import synthetic_count

    def delta(key):
        x = d["effects"].get(key, {}).get("tail4_ap")
        return f"{x['mean']:+.3f} [{x['t_ci95'][0]:+.3f}, {x['t_ci95'][1]:+.3f}]" if x and "t_ci95" in x else "–"

    rows = []
    for run, label in (("run3_imb", "none (run 3)"), ("run7_syn25", "25% of the filtered pool"), ("run7_syn50", "50%"),
                       ("run4b_calib", "100% (run 4b)"), ("run8_base", "base SD v1.5, same counts as 4b")):
        st = d["config_stats"].get(run)
        if not st:
            continue
        x = st["tail4_ap"]
        n = synthetic_count(run)
        rows.append(f"<tr><td>{label}</td><td>{n:,}</td><td>{x['mean']:.3f} ± {x['sd']:.3f}</td>"
                    f"<td>{'–' if run == 'run3_imb' else delta(f'{run}_minus_run3_imb')}</td></tr>")
    head = "<tr><th>Synthetic data</th><th>images</th><th>tail-4 PR-AUC, mean ± SD</th><th>Δ vs run 3 [95% over seeds]</th></tr>"
    sweep = [d["effects"].get(f"{r}_minus_run3_imb", {}).get("tail4_ap") for r in ("run7_syn25", "run7_syn50", "run4b_calib")]
    null = all(x and "t_ci95" in x and x["t_ci95"][0] <= 0 <= x["t_ci95"][1] for x in sweep)
    out = ("<h3>Does the amount or the generator matter?</h3>"
           "<p>Two more ablations, each trained with four seeds. <strong>Amount:</strong> the filter kept fewer images "
           "for most tail findings than there are real ones, so instead of adding one or three times the real count we "
           "used a quarter, half or all of the filtered pool. "
           + ("No amount differs reliably from the baseline, and there is no trend with the amount." if null
              else "See the table for the paired differences.") + "</p>"
           f"<div class='table-wrap'><table>{head}{''.join(rows)}</table></div>")
    if fb and fl:
        out += (f"<p><strong>Generator:</strong> we generated the same prompts with the same seeds using Stable Diffusion "
                f"without our LoRA. It draws anatomy illustrations, not X-rays, yet {fb['n_kept_total']:,} of its images "
                f"passed the BiomedCLIP filter, against {fl['n_kept_total']:,} LoRA images. The filter compares a finding "
                f"prompt with &ldquo;normal chest x-ray&rdquo;; it never asks whether the image is a radiograph at all. %GENWEB%</p>")
        e = d["effects"].get("run8_base_minus_run4b_calib", {}).get("tail4_ap")
        gen = ""
        if e and "t_ci95" in e:
            lo, hi = e["t_ci95"]
            gen = (f"Training on the same number of base-model images instead of LoRA images changes tail-4 PR-AUC by "
                   f"{delta('run8_base_minus_run4b_calib')}: "
                   + ("no reliable difference." if lo <= 0 <= hi else ("a gain." if lo > 0 else "a loss.")))
        out = out.replace("%GENWEB%", gen)
        out += fig("base_vs_lora_grid", "Same prompt and seed: LoRA-adapted (left of each pair) vs. base Stable Diffusion.")
    return out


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
<div class="links"><a href="report.pdf">Report (PDF)</a><a href="slides.pdf">Slides (PDF)</a><a href="slides.pptx">Slides (PPTX)</a><a href="https://github.com/apslying/med_aug">Code</a></div>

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
{filter_explainer()}
{fig('filter_hist', 'BiomedCLIP score for real validation positives and synthetic images; vertical line: threshold.')}

<h2>Results</h2>
{results_table()}
<p class="note">PR-AUC = average precision. Brackets: 95% interval from 1,000 patient-level bootstrap resamples of the
test set. Sensitivity uses a threshold fixed on validation at 95% specificity.</p>
{comparison_sentence()}
{run4b_sentence()}
{seed_section()}
{ablation_section()}
{fig('tail_ap', 'Test PR-AUC per tail finding with 95% bootstrap intervals.')}
{fig('sens95', 'Test sensitivity at the validation-locked 95%-specificity threshold.')}
{fig('calibration', 'Reliability of predicted probabilities for the tail findings.')}

<h2>What we take away</h2>
<p>In this setup, synthetic images of rare findings did not reliably help a classifier that already reweights its loss. The tail
gains we measured came from ordinary augmentation and from reweighting. The weak link is the generator: a general-purpose
diffusion model adapted with a LoRA learned what NIH X-rays look like, not what hernia or edema look like, and the zero-shot
filter is too weak a check: it even passes illustrations from the unadapted model. A generator pretrained on radiographs and reports, and a finding-level check stronger than a zero-shot CLIP
score, are the two changes most likely to alter this result.</p>

<h2>Limitations</h2>
<ul>
<li>ChestX-ray14 labels were mined from report text and are noisy.</li>
<li>A synthetic image's label is its prompt's label; no radiologist checked them.</li>
<li>With equal random seeds, the generator produced nearly the same image for different finding prompts: it learned
the NIH image style far better than the findings. The zero-shot filter is the only check on class content, and it
passes non-radiograph illustrations from the base model.</li>
<li>Four training seeds for the key runs and the ablations, one for the others. The generator is general-domain Stable Diffusion with LoRA, not a model pretrained on X-rays.</li>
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
