"""results/*.json -> report/tables.tex (LaTeX tables used by report and slides). Every number is read, none typed.

Usage: PYTHONPATH=src python report/make_tables.py
"""
import json
from pathlib import Path

from medaug.paths import RESULTS, pretty, tail_classes

OUT = Path(__file__).resolve().parent / "tables.tex"
RUNS = [("run1_raw", "BCE, no aug."), ("run2_aug", "BCE + aug."), ("run3_imb", "Weighted BCE + aug."),
        ("run4_ours", "Weighted BCE + aug. + synthetic (ours)"), ("run5_bce_syn", "BCE + aug. + synthetic"),
        ("run4b_calib", "4b: as (ours), calibrated dedup (post-hoc)")]


def load(name):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def ci(v, lohi):
    return f"{v:.3f} {{\\scriptsize[{lohi[0]:.3f}, {lohi[1]:.3f}]}}"


def main_table(res):
    tail = tail_classes()
    lines = [r"\begin{table}[t]", r"\centering", r"\caption{Test results on the official ChestX-ray14 test list "
             r"(25{,}596 images). PR-AUC with 95\% patient-level bootstrap intervals (1{,}000 resamples). "
             r"Sens@95: sensitivity at a 95\%-specificity threshold fixed on validation, averaged over the tail-4.}",
             r"\label{tab:main}", r"\small", "%BODY%"]
    body = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Run & Macro PR-AUC & Tail-4 PR-AUC & Macro AUROC & Sens@95 (tail) & Macro F1 & ECE \\", r"\midrule"]
    for run, name in RUNS:
        r = res.get(run)
        if r is None:
            continue
        b = r["bootstrap"]
        sens = sum(r["sens_at_95spec"][c]["test_sens"] for c in tail) / len(tail)
        body.append(f"{name} & {ci(r['macro_ap'], b['macro_ap_ci95'])} & {ci(r['tail4_ap'], b['tail4_ap_ci95'])} & "
                     f"{r['macro_auroc']:.3f} & {sens:.3f} & {r['macro_f1_val_tuned']:.3f} & {r['macro_ece']:.4f} \\\\")
    body += [r"\bottomrule", r"\end{tabular}"]
    (OUT.parent / "maintable_body.tex").write_text("\n".join(body) + "\n")  # bare tabular, used by slides
    lines[lines.index("%BODY%")] = "\\resizebox{\\linewidth}{!}{%\n" + "\n".join(body) + "}"
    lines += [r"\end{table}"]
    return "\n".join(lines)


def tail_table(res):
    tail = tail_classes()
    cols = " & ".join(f"\\multicolumn{{2}}{{c}}{{{pretty(c).capitalize()}}}" for c in tail)
    sub = " & ".join(["AP & Sens@95"] * len(tail))
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Per tail-class test AP and sensitivity at val-locked 95\% specificity (test specificity in "
             r"results/\textless run\textgreater.json).}", r"\label{tab:tail}", r"\small",
             r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{l" + "cc" * len(tail) + "}", r"\toprule", f"Run & {cols} \\\\", f" & {sub} \\\\",
             r"\midrule"]
    for run, name in RUNS:
        r = res.get(run)
        if r is None:
            continue
        cells = " & ".join(f"{r['per_class_ap'][c]:.3f} & {r['sens_at_95spec'][c]['test_sens']:.3f}" for c in tail)
        lines.append(f"{name} & {cells} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines)


def compare_macros():
    """\\newcommand macros for in-text numbers from compare_*.json, e.g. \\DiffTailFourAP."""
    out = []
    c = load("compare_run4_ours_vs_run3_imb.json")
    if c:
        out += [f"\\newcommand{{\\DiffTailFourAP}}{{{c['tail4_ap_diff']:+.3f}}}",
                f"\\newcommand{{\\DiffTailFourCI}}{{[{c['tail4_ap_diff_ci95'][0]:+.3f}, {c['tail4_ap_diff_ci95'][1]:+.3f}]}}",
                f"\\newcommand{{\\DiffMacroAP}}{{{c['macro_ap_diff']:+.3f}}}",
                f"\\newcommand{{\\DiffMacroCI}}{{[{c['macro_ap_diff_ci95'][0]:+.3f}, {c['macro_ap_diff_ci95'][1]:+.3f}]}}"]
    return "\n".join(out)


MACRO_NAME = {"run1_raw": "RunOne", "run2_aug": "RunTwo", "run3_imb": "RunThree", "run4_ours": "RunFour",
              "run5_bce_syn": "RunFive", "run4b_calib": "RunFourB", "run6_unfilt": "RunSix",
              "run3_imb_s1": "RunThreeSOne", "run4b_calib_s1": "RunFourBSOne"}
ABLATIONS = [("run3_imb", "Weighted BCE + aug. (run 3)"),
             ("run4b_calib", "+ filtered synthetic, calibrated dedup (run 4b)"),
             ("run6_unfilt", "+ \\emph{unfiltered} synthetic, same per-class counts as 4b (run 6)")]


def seed_table():
    d = load("seed_summary.json")
    if not d:
        return ""
    import numpy as np
    rows = [("run3_imb", "Weighted BCE + aug. (run 3)"), ("run4_ours", "+ filtered synthetic (run 4)"),
            ("run4b_calib", "+ filtered synthetic, calibrated dedup (run 4b)")]
    seeds = d["seeds"]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Test tail-4 PR-AUC per training seed (seed 0 = main runs). The spread across seeds of the "
             r"\emph{same} configuration is as large as the differences between configurations.}",
             r"\label{tab:seeds}", r"\small", r"\begin{tabular}{l" + "c" * len(seeds) + "c}", r"\toprule",
             "Configuration & " + " & ".join(f"seed {s}" for s in seeds) + r" & mean $\pm$ SD \\", r"\midrule"]
    for run, label in rows:
        vals = [d["per_run"].get(f"{run}_s{s}", {}).get("tail4_ap") for s in seeds]
        got = [v for v in vals if v is not None]
        cells = " & ".join(f"{v:.3f}" if v is not None else "--" for v in vals)
        ms = f"{np.mean(got):.3f} $\\pm$ {np.std(got, ddof=1):.3f}" if len(got) > 1 else "--"
        lines.append(f"{label} & {cells} & {ms} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    start = next(i for i, l in enumerate(lines) if l.startswith(r"\begin{tabular}"))
    (OUT.parent / "seedtable_body.tex").write_text("\n".join(lines[start:-1]) + "\n")  # bare tabular for slides
    return "\n".join(lines)


def ablation_table():
    rows = [(n, load(f"{r}.json")) for r, n in ABLATIONS]
    rows = [(n, r) for n, r in rows if r]
    if len(rows) < len(ABLATIONS):
        return ""
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Filter ablation (seed 0): BiomedCLIP-filtered vs.\ unfiltered synthetic images at equal per-class counts. "
             r"95\% patient-level bootstrap intervals.}", r"\label{tab:ablation}", r"\small",
             r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lccc}", r"\toprule",
             r"Configuration & Macro PR-AUC & Tail-4 PR-AUC & ECE \\", r"\midrule"]
    for n, r in rows:
        b = r["bootstrap"]
        lines.append(f"{n} & {ci(r['macro_ap'], b['macro_ap_ci95'])} & {ci(r['tail4_ap'], b['tail4_ap_ci95'])} & "
                     f"{r['macro_ece']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines)


def run_macros():
    """Per-run numbers, e.g. \\TailRunFour, \\TailRunFourCI, \\MacroRunFour, \\EceRunFour, \\APHerniaRunFour;
    per-comparison, e.g. \\DTailRunFourVsRunThree, \\DTailRunFourVsRunThreeCI, \\DMacro..., \\SigTail... (yes/no)."""
    out = []
    for run, m in MACRO_NAME.items():
        r = load(f"{run}.json")
        if not r:
            continue
        b = r["bootstrap"]
        out += [f"\\newcommand{{\\Macro{m}}}{{{r['macro_ap']:.3f}}}",
                f"\\newcommand{{\\Macro{m}CI}}{{[{b['macro_ap_ci95'][0]:.3f}, {b['macro_ap_ci95'][1]:.3f}]}}",
                f"\\newcommand{{\\Tail{m}}}{{{r['tail4_ap']:.3f}}}",
                f"\\newcommand{{\\Tail{m}CI}}{{[{b['tail4_ap_ci95'][0]:.3f}, {b['tail4_ap_ci95'][1]:.3f}]}}",
                f"\\newcommand{{\\Auroc{m}}}{{{r['macro_auroc']:.3f}}}",
                f"\\newcommand{{\\Ece{m}}}{{{r['macro_ece']:.3f}}}"]
        for c in tail_classes():
            out.append(f"\\newcommand{{\\AP{c}{m}}}{{{r['per_class_ap'][c]:.3f}}}")
            out.append(f"\\newcommand{{\\Sens{c}{m}}}{{{r['sens_at_95spec'][c]['test_sens']:.3f}}}")
    for a_run, ma in MACRO_NAME.items():
        for b_run, mb in MACRO_NAME.items():
            c = load(f"compare_{a_run}_vs_{b_run}.json")
            if not c:
                continue
            k = f"{ma}Vs{mb}"
            out += [f"\\newcommand{{\\DTail{k}}}{{{c['tail4_ap_diff']:+.3f}}}",
                    f"\\newcommand{{\\DTail{k}CI}}{{[{c['tail4_ap_diff_ci95'][0]:+.3f}, {c['tail4_ap_diff_ci95'][1]:+.3f}]}}",
                    f"\\newcommand{{\\DMacro{k}}}{{{c['macro_ap_diff']:+.3f}}}",
                    f"\\newcommand{{\\DMacro{k}CI}}{{[{c['macro_ap_diff_ci95'][0]:+.3f}, {c['macro_ap_diff_ci95'][1]:+.3f}]}}"]
    return "\n".join(out)


def seed_macros():
    """From results/seed_summary.json: \\SeedN, \\SeedTailMeanFour(B), \\SeedTailCIFour(B), \\SeedTailListFour(B),
    \\SeedMacroMeanFour(B), \\SeedMacroCIFour(B), \\BaseSeedTailSD, \\BaseSeedTailRange, \\BaseSeedTailValues."""
    d = load("seed_summary.json")
    if not d:
        return ""
    out = []
    for key, m in (("run4_ours_minus_run3_imb", "Four"), ("run4b_calib_minus_run3_imb", "FourB")):
        e = d["effects"].get(key)
        if not e:
            continue
        for metric, tag in (("tail4_ap", "Tail"), ("macro_ap", "Macro")):
            x = e[metric]
            out.append(f"\\newcommand{{\\Seed{tag}Mean{m}}}{{{x['mean']:+.3f}}}")
            out.append(f"\\newcommand{{\\Seed{tag}N{m}}}{{{x['n_seeds']}}}")
            out.append(f"\\newcommand{{\\Seed{tag}List{m}}}{{{', '.join(f'{v:+.3f}' for v in x['per_seed'])}}}")
            if "t_ci95" in x:
                out.append(f"\\newcommand{{\\Seed{tag}CI{m}}}{{[{x['t_ci95'][0]:+.3f}, {x['t_ci95'][1]:+.3f}]}}")
                out.append(f"\\newcommand{{\\Seed{tag}SD{m}}}{{{x['sd']:.3f}}}")
    b = d["baseline_seed_spread"]["tail4_ap"]
    out += [f"\\newcommand{{\\BaseSeedTailSD}}{{{b['sd']:.3f}}}",
            f"\\newcommand{{\\BaseSeedTailRange}}{{{b['range']:.3f}}}",
            f"\\newcommand{{\\BaseSeedTailValues}}{{{', '.join(f'{v:.3f}' for v in b['values'])}}}",
            f"\\newcommand{{\\BaseSeedN}}{{{len(b['values'])}}}"]
    return "\n".join(out)


def filter_macros():
    """Filter / diagnostic numbers as macros, e.g. \\FilterKept, \\KeptCalibHernia, \\TauEdema, \\RealNNMedian."""
    out = []
    for name, suffix in (("filter_stats.json", ""), ("filter_stats_calib.json", "Calib")):
        f = load(name)
        if not f:
            continue
        out.append(f"\\newcommand{{\\FilterKept{suffix}}}{{{f['n_kept_total']:,}}}".replace(",", "{,}"))
        out.append(f"\\newcommand{{\\Dedup{suffix}}}{{{f['dedup_cos']}}}")
        for c, v in f["per_class"].items():
            out.append(f"\\newcommand{{\\Kept{suffix}{c}}}{{{v['kept_after_dedup']}}}")
            if not suffix:
                out.append(f"\\newcommand{{\\Pass{c}}}{{{v['pass_fidelity']}}}")
                out.append(f"\\newcommand{{\\Gen{c}}}{{{v['generated']:,}}}".replace(",", "{,}"))
                out.append(f"\\newcommand{{\\Tau{c}}}{{{f['tau'][c]:+.3f}}}")
    d = load("filter_diag.json")
    if d:
        rr, ss, sr = d["real_real_other_patient"], d["syn_syn_all"], d["syn_to_real_train"]
        out += [f"\\newcommand{{\\RealNNMedian}}{{{rr['q50']:.3f}}}",
                f"\\newcommand{{\\RealNNQNinetyFive}}{{{rr['q95']:.3f}}}",
                f"\\newcommand{{\\RealNNFracAbove}}{{{100 * rr['frac_gt_0.95']:.0f}\\%}}",
                f"\\newcommand{{\\SynNNMedian}}{{{ss['q50']:.3f}}}",
                f"\\newcommand{{\\SynRealNNQNinetyNine}}{{{sr['q99']:.3f}}}"]
    return "\n".join(out)


def main():
    res = {r: load(f"{r}.json") for r, _ in RUNS}
    res = {k: v for k, v in res.items() if v}
    parts = ["% generated by report/make_tables.py -- do not edit by hand", compare_macros(), filter_macros(), run_macros(), seed_macros()]
    (OUT.parent / "tables_macros.tex").write_text("\n".join(parts) + "\n")  # macros only (slides preamble)
    tables = ["% generated by report/make_tables.py -- do not edit by hand (macros: tables_macros.tex)"]
    if res:
        tables += [main_table(res), tail_table(res), seed_table(), ablation_table()]
    OUT.write_text("\n\n".join(tables) + "\n")
    print(f"wrote {OUT} ({len(res)} runs)")


if __name__ == "__main__":
    main()
