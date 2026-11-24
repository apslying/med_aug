"""Editable 16:9 PPTX (real text boxes, native table, speaker notes) + slides/speaker_notes.md.

Usage: PYTHONPATH=src python slides/make_pptx.py
Numbers come from results/*.json; figures from figures/*.png.
"""
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from medaug.paths import FIGURES, RESULTS, pretty, tail_classes

OUT = Path(__file__).resolve().parent
INK, INK2, TAIL = RGBColor(0x0B, 0x0B, 0x0B), RGBColor(0x52, 0x51, 0x4E), RGBColor(0xEB, 0x68, 0x34)
RUNS = [("run1_raw", "1 BCE, no aug."), ("run2_aug", "2 BCE + aug."), ("run3_imb", "3 Weighted BCE + aug."),
        ("run4_ours", "4 Weighted BCE + aug. + synthetic (ours)"), ("run5_bce_syn", "5 BCE + aug. + synthetic"),
        ("run4b_calib", "4b As 4, calibrated dedup (post-hoc)")]


def load(name):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def add_title(slide, text):
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.9))
    p = tb.text_frame.paragraphs[0]
    p.text = text
    p.font.size, p.font.bold, p.font.color.rgb = Pt(30), True, INK


def add_bullets(slide, items, left=0.6, top=1.4, width=12.0, height=5.5, size=20):
    tf = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height)).text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = "• " + it
        p.font.size, p.font.color.rgb = Pt(size), INK2
        p.space_after = Pt(10)


def add_fig(slide, name, left, top, width=None, height=None):
    path = FIGURES / f"{name}.png"
    if path.exists():
        slide.shapes.add_picture(str(path), Inches(left), Inches(top),
                                 Inches(width) if width else None, Inches(height) if height else None)
        return True
    return False


def add_table(slide, header, rows, left=0.5, top=1.5, width=12.3, size=13):
    t = slide.shapes.add_table(len(rows) + 1, len(header), Inches(left), Inches(top), Inches(width),
                               Inches(0.45 * (len(rows) + 1))).table
    for j, h in enumerate(header):
        t.cell(0, j).text = h
    for i, r in enumerate(rows, 1):
        for j, v in enumerate(r):
            t.cell(i, j).text = v
    for row in t.rows:
        for cell in row.cells:
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(size)


def results_rows():
    tail = tail_classes()
    rows = []
    for run, name in RUNS:
        r = load(f"{run}.json")
        if not r:
            continue
        b = r["bootstrap"]
        sens = sum(r["sens_at_95spec"][c]["test_sens"] for c in tail) / len(tail)
        rows.append([name, f"{r['macro_ap']:.3f} [{b['macro_ap_ci95'][0]:.3f}, {b['macro_ap_ci95'][1]:.3f}]",
                     f"{r['tail4_ap']:.3f} [{b['tail4_ap_ci95'][0]:.3f}, {b['tail4_ap_ci95'][1]:.3f}]",
                     f"{r['macro_auroc']:.3f}", f"{sens:.3f}", f"{r['macro_ece']:.3f}"])
    return rows


def comparison_text():
    c = load("compare_run4_ours_vs_run3_imb.json")
    if not c:
        return "Run 4 vs run 3: pending."
    lo, hi = c["tail4_ap_diff_ci95"]
    word = "significant" if c["tail4_ap_significant"] else "not significant (CI includes 0)"
    return f"Run 4 − run 3, tail-4 PR-AUC: {c['tail4_ap_diff']:+.3f} [{lo:+.3f}, {hi:+.3f}] → {word}"


def seed_rows():
    d = load("seed_summary.json")
    if not d:
        return [], ""
    import numpy as np
    rows = []
    for run, label in (("run3_imb", "Weighted BCE + aug. (run 3)"), ("run4_ours", "+ filtered synthetic (run 4)"),
                       ("run4b_calib", "+ filtered, calibrated dedup (run 4b)")):
        vals = [d["per_run"].get(f"{run}_s{s}", {}).get("tail4_ap") for s in d["seeds"]]
        got = [v for v in vals if v is not None]
        rows.append([label] + [f"{v:.3f}" if v is not None else "–" for v in vals]
                    + [f"{np.mean(got):.3f} ± {np.std(got, ddof=1):.3f}" if len(got) > 1 else "–"])
    parts = []
    for key, lab in (("run4_ours_minus_run3_imb", "Run 4"), ("run4b_calib_minus_run3_imb", "Run 4b")):
        e = d["effects"][key]["tail4_ap"]
        if "t_ci95" in e:
            parts.append(f"{lab} − run 3 per seed: {', '.join(f'{v:+.3f}' for v in e['per_seed'])}; mean {e['mean']:+.3f}, "
                         f"95% interval over seeds [{e['t_ci95'][0]:+.3f}, {e['t_ci95'][1]:+.3f}]")
    return rows, "\n".join(parts)


def conclusion_bullets():
    d = load("seed_summary.json")
    out = []
    if d and "t_ci95" in d["effects"]["run4_ours_minus_run3_imb"]["tail4_ap"]:
        e = d["effects"]["run4_ours_minus_run3_imb"]["tail4_ap"]
        e2 = d["effects"]["run4b_calib_minus_run3_imb"]["tail4_ap"]
        b = d["baseline_seed_spread"]["tail4_ap"]
        out += [f"Over {e['n_seeds']} seeds, synthetic images change tail-4 PR-AUC by {e['mean']:+.3f} "
                f"[{e['t_ci95'][0]:+.3f}, {e['t_ci95'][1]:+.3f}] (calibrated dedup: {e2['mean']:+.3f} "
                f"[{e2['t_ci95'][0]:+.3f}, {e2['t_ci95'][1]:+.3f}]) → no reliable benefit",
                f"The baseline alone varies by {b['range']:.3f} across seeds; one seed looked 'significant', the average does not"]
    else:
        out.append(comparison_text())
    r1, r2 = load("run1_raw.json"), load("run2_aug.json")
    if r1 and r2:
        out.append(f"Tail gains come from augmentation ({r1['tail4_ap']:.3f} → {r2['tail4_ap']:.3f}) and reweighting, not synthesis")
    f0 = load("filter_stats.json")
    n_edema = f0["per_class"]["Edema"]["pass_fidelity"] if f0 else "?"
    out += [f"Bottleneck: the generator reproduces NIH style, not the findings ({n_edema} Edema images pass the filter)",
            "Next: radiograph-pretrained generator; finding-level checks beyond zero-shot CLIP"]
    return out


ABL_ROWS = [("run3_imb", "0% (run 3)"), ("run7_syn25", "25% of filtered pool"), ("run7_syn50", "50%"),
            ("run4b_calib", "100% (run 4b)"), ("run8_base", "base SD v1.5, = counts of 4b")]


def interval_word(x):
    lo, hi = x["t_ci95"]
    return "a gain" if lo > 0 else ("a loss" if hi < 0 else "no reliable difference (interval includes 0)")


def ablation_rows():
    """Ablations 2-3: per config #synthetic, tail-4 mean ± SD over seeds, paired Δ vs run 3 with t-interval."""
    d = load("seed_summary.json")
    if not d or "config_stats" not in d:
        return []
    import sys
    sys.path.insert(0, str(OUT.parent / "report"))
    from make_tables import synthetic_count
    rows = []
    for run, label in ABL_ROWS:
        st = d["config_stats"].get(run)
        if not st:
            continue
        x = st["tail4_ap"]
        e = d["effects"].get(f"{run}_minus_run3_imb", {}).get("tail4_ap")
        delta = f"{e['mean']:+.3f} [{e['t_ci95'][0]:+.3f}, {e['t_ci95'][1]:+.3f}]" if e and "t_ci95" in e else "–"
        n = synthetic_count(run)
        rows.append([label, f"{n:,}" if n is not None else "–", f"{x['mean']:.3f} ± {x['sd']:.3f}", delta])
    return rows


def ablation_text():
    d, fb, fl = load("seed_summary.json"), load("filter_stats_base_calib.json"), load("filter_stats_calib.json")
    out = []
    if d:
        sweep = [d["effects"].get(f"{r}_minus_run3_imb", {}).get("tail4_ap") for r in ("run7_syn25", "run7_syn50", "run4b_calib")]
        if all(x and "t_ci95" in x for x in sweep):
            word = ("no reliable difference at any amount" if all(x["t_ci95"][0] <= 0 <= x["t_ci95"][1] for x in sweep)
                    else "see table")
            out.append(f"Amount: 25 / 50 / 100% → {word}, no trend")
    if fb and fl:
        out.append(f"Base SD draws illustrations, yet {fb['n_kept_total']:,} pass the filter vs. {fl['n_kept_total']:,} for LoRA")
    e = d and d["effects"].get("run8_base_minus_run4b_calib", {}).get("tail4_ap")
    if e and "t_ci95" in e:
        out.append(f"Base − LoRA (equal counts): {e['mean']:+.3f} [{e['t_ci95'][0]:+.3f}, {e['t_ci95'][1]:+.3f}] → {interval_word(e)}")
    return out


def abl_note():
    d, fb, fl = load("seed_summary.json"), load("filter_stats_base_calib.json"), load("filter_stats_calib.json")
    sweep = [d["effects"].get(f"{r}_minus_run3_imb", {}).get("tail4_ap") for r in ("run7_syn25", "run7_syn50", "run4b_calib")] if d else []
    null = bool(sweep) and all(x and "t_ci95" in x and x["t_ci95"][0] <= 0 <= x["t_ci95"][1] for x in sweep)
    h_ratio = (fl["per_class"]["Hernia"]["kept_after_dedup"] / load("split_stats.json")["positives"]["train"]["Hernia"]
               if fl else float("nan"))
    note = ("Two ablations, each with four seeds. First, the amount: a quarter, half or all of the filtered pool. "
            + ("None of them differs reliably from the baseline, and more synthetic data does not help more, "
               f"not even for hernia, where the full pool is {h_ratio:.1f} times its real count. " if null
               else "The table gives the paired differences per amount. "))
    if fb and fl:
        note += (f"Second, the generator. Without the LoRA, Stable Diffusion draws anatomy illustrations, on the right, "
                 f"yet {fb['n_kept_total']:,} of them pass the BiomedCLIP filter, against {fl['n_kept_total']:,} LoRA images. "
                 "So the filter does not reject images that are not radiographs. ")
    e = d and d["effects"].get("run8_base_minus_run4b_calib", {}).get("tail4_ap")
    if e and "t_ci95" in e:
        lo, hi = e["t_ci95"]
        if lo <= 0 <= hi:
            note += ("Training on the same number of base images gives no reliable difference from the LoRA images, "
                     "which says the classifier gains little from either kind.")
        else:
            note += (f"Training on the same number of base images is {'better' if lo > 0 else 'worse'} than on the LoRA "
                     "images, and the interval excludes zero.")
    return note


def build():
    st = load("split_stats.json")
    tr = st["positives"]["train"]
    tail = tail_classes()
    filt = load("filter_stats.json")
    rr = {r: load(f"{r}.json") for r, _ in RUNS}
    c43 = load("compare_run4_ours_vs_run3_imb.json")
    t = {r: (v["tail4_ap"] if v else float("nan")) for r, v in rr.items()}
    slides = [
        ("title", "Controlled Generative Augmentation for Long-Tailed Multi-Label Chest X-ray Classification",
         ["Hengyi Wu · Texas A&M University · November 30, 2026"],
         "Can diffusion-generated chest X-rays help a classifier on the rarest findings, once we compare against a "
         "fair imbalance baseline? That is the whole talk in one question."),
        ("fig", "The problem: a long tail of findings",
         [f"Patient-disjoint train split: Hernia {tr['Hernia']:,} positives vs. Infiltration {tr['Infiltration']:,}",
          "Tail-4: " + ", ".join(pretty(c) for c in tail),
          "Reweighting changes how much rare cases count; it cannot add new examples"],
         f"In our training split hernia has {tr['Hernia']:,} positive images and infiltration {tr['Infiltration']:,}. "
         "A weighted loss helps the optimizer, but the model still sees the same few hernia images. We focus on the four rarest findings."),
        ("text", "Research question",
         ["Do filtered synthetic tail-class images improve tail detection beyond a reweighted loss?",
          "Measured on the untouched official test list",
          "Every claim with a 95% patient-level bootstrap interval"],
         "Three things matter here. The comparison is against weighted BCE, not plain BCE. The test set is the official "
         "list, never touched. And every claim carries a bootstrap interval, so we only say 'better' when the interval excludes zero."),
        ("text", "Related work and positioning",
         ["CheXNet: DenseNet-121 on ChestX-ray14 → our backbone",
          "Focal, class-balanced, asymmetric loss: loss-level reweighting → our baseline",
          "Latent diffusion; RoentGen: text-to-image CXR generation (RoentGen-v2 gated)",
          "LoRA: cheap adaptation of SD v1.5 to NIH images; BiomedCLIP: fidelity filter",
          "Gap: augmentation tested against a strong imbalance baseline, calibrated filter, CIs"],
         "Prior augmentation work often compares to plain BCE. We keep the weighted loss inside our method, so any gain "
         "must come from the images. RoentGen version 2 needs MIMIC credentialing, so we adapt Stable Diffusion 1.5 with LoRA."),
        ("text", "Pipeline",
         ["Patient-disjoint split → LoRA on SD v1.5 (train only) → prompts copying real label co-occurrences",
          "→ DPM-Solver++ 25 steps → BiomedCLIP fidelity filter (τ from real val positives) + dedup",
          "→ real + synthetic train → DenseNet-121, weighted BCE → real test, val-locked thresholds"],
         "Left to right: we split by patient, then fine-tune Stable Diffusion 1.5 with a LoRA on training images only. Prompts "
         "copy the full label set of real training images, so co-occurrences stay realistic. We generate about five thousand "
         "images, score each with BiomedCLIP, keep those above a threshold set so 85 percent of real validation positives "
         "would pass, remove near-duplicates, and train DenseNet-121 on real plus synthetic."),
        ("text", "No leakage by construction",
         [f"Test = official list, untouched ({st['n_images']['test']:,} images, {st['n_patients']['test']:,} patients)",
          "Train/val: StratifiedGroupKFold by patient; zero patient overlap asserted",
          "LoRA data, prompts, normalization: train only",
          "Thresholds, early stopping, filter τ: validation only"],
         "Many patients have ten or more scans. If we split by image, the same person's anatomy ends up in train and "
         "validation, and thresholds tuned on validation look better than they are. So we group by patient everywhere, assert "
         "zero overlap, and never touch the official test list. Everything generative and every normalization statistic "
         "comes from the training split; validation only picks thresholds and stops training."),
        ("table", "Results on the official test list", [comparison_text()],
         (f"Read the tail-4 column. Augmentation alone moves tail-4 PR-AUC from {t['run1_raw']:.3f} to {t['run2_aug']:.3f}; "
          f"weighting adds a little more, to {t['run3_imb']:.3f}. Adding the filtered synthetic images gives {t['run4_ours']:.3f}. "
          + (f"The paired difference to run 3 is {c43['tail4_ap_diff']:+.3f} with an interval from "
             f"{c43['tail4_ap_diff_ci95'][0]:+.3f} to {c43['tail4_ap_diff_ci95'][1]:+.3f}, which includes zero, so there is no "
             "significant difference for this seed. The next slide shows why one seed is not enough." if c43 else ""))),
        ("seeds", "One seed is not enough", [],
         "The bootstrap only resamples test patients. Retraining the same baseline with other seeds moved tail-4 PR-AUC "
         "about as much as the effect we were looking for. Seed one alone would have shown a significant gain; averaged "
         "over four seeds, the interval for the synthetic effect includes zero. That is the result we report."),
        ("abl", "Ablations: amount of synthetic data and generator", ablation_text(), abl_note()),
        ("synth", "Synthetic images and filtering",
         ([f"{pretty(c)}: {v['kept_after_dedup']:,} kept of {v['generated']:,}" for c, v in filt["per_class"].items()]
          if filt else ["Filter statistics pending"]),
         "Left, real training images; right, synthetic ones. The synthetic images look like clean NIH PA films, but they "
         "are more uniform than real ones, and with equal seeds the generator made nearly the same image for different "
         "findings. The filter confirms it: synthetic scores sit far below real positives, and no Edema image passed. "
         "The generator learned the style, not the findings."),
        ("text", "Limitations",
         ["Labels NLP-mined from reports, noisy", "Synthetic label = prompt label; no radiologist check",
          "Weak class conditioning; zero-shot filter passes non-radiographs",
          "Four seeds for runs 3/4/4b and the ablations, one for runs 1/2/5/6; general-domain SD v1.5 + LoRA"],
         "Four limits. Labels were mined from report text and are noisy. A synthetic image's label is just its prompt; "
         "nobody checked it. Runs 3, 4, 4b and the two ablations have four training seeds; runs 1, 2, 5 and 6 have one. And we used a "
         "general-domain generator; a model pretrained on radiographs and reports could behave differently, so our "
         "null result is about this generator, not about synthesis in general."),
        ("text", "Conclusion", conclusion_bullets(),
         "Answer: in our setting, filtered synthetic images do not improve tail detection beyond a weighted loss. "
         "The generator reproduces NIH style but not the findings, and a zero-shot filter cannot even tell a radiograph from an illustration. A radiograph-pretrained "
         "generator and finding-level checks are the changes most likely to alter this."),
    ]
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    notes_md = ["# Speaker notes (~8 min; ~60 words per slide)\n"]
    for k, (kind, title, bullets, note) in enumerate(slides, 1):
        s = prs.slides.add_slide(blank)
        if kind == "title":
            tb = s.shapes.add_textbox(Inches(0.8), Inches(2.4), Inches(11.7), Inches(2)).text_frame
            tb.word_wrap = True
            tb.paragraphs[0].text = title
            tb.paragraphs[0].font.size, tb.paragraphs[0].font.bold = Pt(36), True
            p = tb.add_paragraph(); p.text = bullets[0]; p.font.size = Pt(20); p.font.color.rgb = INK2
        else:
            add_title(s, title)
        if kind in ("text",):
            add_bullets(s, bullets)
        elif kind == "fig":
            add_fig(s, "class_freq", 0.4, 1.3, height=5.6)
            add_bullets(s, bullets, left=7.2, top=1.6, width=5.6, size=18)
        elif kind == "table":
            add_table(s, ["Run", "Macro PR-AUC [95% CI]", "Tail-4 PR-AUC [95% CI]", "AUROC", "Tail sens@95", "ECE"],
                      results_rows())
            add_bullets(s, bullets, top=5.4, size=18)
        elif kind == "seeds":
            rows, txt = seed_rows()
            if rows:
                add_table(s, ["Configuration", "seed 0", "seed 1", "seed 2", "seed 3", "mean ± SD"], rows, top=1.6, size=15)
                add_bullets(s, [txt], top=4.2, size=18)
        elif kind == "abl":
            rows = ablation_rows()
            if rows:
                add_table(s, ["Synthetic data", "# images", "Tail-4 (mean ± SD)", "Δ vs run 3 [95% over seeds]"], rows,
                          left=0.4, top=1.3, width=8.4, size=13)
            add_fig(s, "base_vs_lora_grid", 9.0, 1.2, width=4.1)
            add_bullets(s, bullets, left=0.4, top=4.6, width=8.4, size=16)
        elif kind == "synth":
            if not add_fig(s, "sample_grid", 0.4, 1.3, height=5.8):
                add_fig(s, "lora_grid_step2000", 0.4, 1.3, height=5.8)
            add_bullets(s, bullets, left=7.6, top=1.6, width=5.3, size=18)
        s.notes_slide.notes_text_frame.text = note
        notes_md.append(f"## {k}. {title}\n\n{note}\n")
    prs.save(OUT / "slides.pptx")
    (OUT / "speaker_notes.md").write_text("\n".join(notes_md))
    print(f"wrote {OUT / 'slides.pptx'} ({len(slides)} slides) and speaker_notes.md")


if __name__ == "__main__":
    build()
