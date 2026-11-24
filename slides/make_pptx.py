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


def conclusion_bullets():
    out = [comparison_text()]
    c = load("compare_run4b_calib_vs_run3_imb.json")
    f = load("filter_stats_calib.json")
    if c and f:
        lo, hi = c["tail4_ap_diff_ci95"]
        out.append(f"Post-hoc calibrated dedup ({f['n_kept_total']:,} images): {c['tail4_ap_diff']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    r1, r2 = load("run1_raw.json"), load("run2_aug.json")
    if r1 and r2:
        out.append(f"Tail gains come from augmentation ({r1['tail4_ap']:.3f} → {r2['tail4_ap']:.3f}) and reweighting, not synthesis")
    f0 = load("filter_stats.json")
    n_edema = f0["per_class"]["Edema"]["pass_fidelity"] if f0 else "?"
    out += [f"Bottleneck: the generator reproduces NIH style, not the findings ({n_edema} Edema images pass the filter)",
            "Next: radiograph-pretrained generator; finding-level checks beyond zero-shot CLIP"]
    return out


def build():
    st = load("split_stats.json")
    tr = st["positives"]["train"]
    tail = tail_classes()
    filt = load("filter_stats.json")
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
         "Every generative component sees training data only. The filter threshold is chosen so that 85 percent of real "
         "validation positives would pass, then near-duplicates are removed."),
        ("text", "No leakage by construction",
         [f"Test = official list, untouched ({st['n_images']['test']:,} images, {st['n_patients']['test']:,} patients)",
          "Train/val: StratifiedGroupKFold by patient; zero patient overlap asserted",
          "LoRA data, prompts, normalization: train only",
          "Thresholds, early stopping, filter τ: validation only"],
         "Image-level splits leak the same patient into validation. We group by patient everywhere and assert zero overlap."),
        ("table", "Results on the official test list", [comparison_text()],
         "Read the tail-4 column with its interval. " + comparison_text()),
        ("figs", "Tail findings: AP and sensitivity at 95% specificity", [],
         "Per-finding AP with bootstrap intervals on the left; sensitivity at a 95 percent specificity threshold fixed on validation on the right."),
        ("synth", "Synthetic images and filtering",
         ([f"{pretty(c)}: {v['kept_after_dedup']:,} kept of {v['generated']:,}" for c, v in filt["per_class"].items()]
          if filt else ["Filter statistics pending"]),
         "Left real, right synthetic. With equal seeds the generator made almost the same image for different findings, "
         "so the BiomedCLIP filter is what enforces class content."),
        ("text", "Limitations",
         ["Labels NLP-mined from reports, noisy", "Synthetic label = prompt label; no radiologist check",
          "Weak class conditioning in the generator", "Single seed; general-domain SD v1.5 + LoRA"],
         "These limit how far the conclusion generalizes."),
        ("text", "Conclusion", conclusion_bullets(),
         "Answer: in our setting, filtered synthetic images do not improve tail detection beyond a weighted loss. "
         "The generator reproduces NIH style but not the findings, and the filter catches that. A radiograph-pretrained "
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
        elif kind == "figs":
            add_fig(s, "tail_ap", 0.3, 1.4, width=7.4)
            add_fig(s, "sens95", 7.8, 1.6, width=5.3)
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
