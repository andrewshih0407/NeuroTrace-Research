"""Round 7 PART H7 report: results_cv/round7_handwriting_summary.txt, round7_handwriting_metrics.json and
fig_r7_strokes_only_v2.png from the _round7_partial checkpoints. Refuses to overwrite existing outputs."""
import json
import os
import sys
from datetime import date

import numpy as np

import r6_common as r6
from r7h_common import CANDIDATES, IMAGE_COHORTS, METRICS, PARTIAL, QC_HIGH, QC_LOW, SUMMARY, VARIANT_ROOT_R7
from r7h_run import handpd_and_external, load
from round5 import load_cohort

FIG = os.path.join(os.path.dirname(SUMMARY), "fig_r7_strokes_only_v2.png")
NAME = {"meander": "HandPD meander", "handpd_spiral": "HandPD spiral", "spiral": "Zham spiral",
        "wave": "Zham wave", "fusion": "HandPD fusion"}
NOTE = "not a selection-free estimate"


def fmt(b):
    return (f"acc {b['accuracy']:.3f} [{b['accuracy_ci'][0]:.3f}, {b['accuracy_ci'][1]:.3f}], sens {b['sensitivity']:.3f}, "
            f"spec {b['specificity']:.3f}, AUC {b['auc']:.3f} [{b['auc_ci'][0]:.3f}, {b['auc_ci'][1]:.3f}] "
            f"(n {b['n']}: {b['n_healthy']} HC / {b['n_pd']} PD, floor {b['majority_floor']:.3f})")


def mc(x):
    return f"{x['b_variant_right_orig_wrong']} vs {x['c_variant_wrong_orig_right']}, p = {x['p']:.4f}"


def provenance():
    return ["NeuroTrace Round 7 - PART H7 (handwriting) summary", "=" * 60, "", "PROVENANCE",
            "This analysis plan (Round 7, PART H7) was fixed before running. No rule, threshold, feature, fold or",
            "metric was changed after seeing results. Every number is reported, including worse ones. No earlier",
            "result file was overwritten (caches in results_cv/_round7_partial and data/round7_variants).",
            "Round-5 reference substitution (carried from Round 6): round5_summary.txt / round5_metrics.json are",
            "not on this laptop; results_cv/_round5_partial/analysis1.json is the Round-5 reference.",
            "Pre-stated choices where the plan was silent are in r7h_common.py (docstring), written before any",
            "Round 7 handwriting number existed and before mask v2 touched a NewHandPD image. The template chroma",
            "cut (25) was set from HandPD pixels only (95th percentile of Round-5 template-pixel chroma).",
            "Folds: round-4 StratifiedGroupKFold(5) x 3, seeds 42-44, sklearn 1.8.0. Keras (B0) on CPU (no TF GPU",
            "on native Windows); EfficientNetV2-S and ConvNeXt-T on the RTX 5060 via torch.",
            f"Schedule: run on {date.today().isoformat()}.", ""]


def write(qc, h72, h73):
    L = provenance()
    L += ["H7.1 INK MASK v2 QC (coverage = fraction of ink-v2 pixels, native size; pass band "
          f"{QC_LOW}x-{QC_HIGH}x of HandPD training on white-paper NewHandPD)"]
    for c, d in qc["cohorts"].items():
        L.append(f"  {NAME[c]}: v2 mean {d['v2']['mean']:.4f} (median {d['v2']['median']:.4f}, max {d['v2']['max']:.3f}, "
                 f"empty {d['v2']['n_empty']}, >60% {d['v2']['n_over_60pct']}); round-5 mask mean {d['round5_mask']['mean']:.4f}")
    for k, v in qc["newhandpd"].items():
        for s, d in v.items():
            L.append(f"  NewHandPD {k} {s} ({d['v2']['n_images']} images): v2 mean {d['v2']['mean']:.4f} "
                     f"(empty {d['v2']['n_empty']}); round-5 mask mean {d['round5_mask']['mean']:.4f}")
    for k, c in qc["checks"].items():
        L.append(f"  CHECK {k}: white-paper {c['white_paper_mean']:.4f} / HandPD training {c['handpd_training_mean']:.4f}"
                 f" = {c['ratio']:.2f}x -> {'PASS' if c['pass'] else 'FAIL'}")
    L += [f"  => INK MASK v2 {'PASSED' if qc['pass'] else 'FAILED'} QC."]
    if not qc["pass"]:
        L += ["  It recovers more white-paper ink than the round-5 mask but stays below half of the HandPD",
              "  training coverage, so the mask is reported as failed and H7.2 was not run (pre-stated rule).",
              "  H7.3 therefore uses the Round 5 strokes-only input (within-dataset CV only)."]
    L += ["", "H7.2 STROKES-ONLY v2"]
    if h72.get("stopped"):
        L.append(f"  NOT RUN: {h72['reason']}.")
    else:
        for c in IMAGE_COHORTS + ("fusion",):
            r = h72[c]
            L += [f"  {NAME[c]}:", f"      original           {fmt(r['original'])}",
                  f"      strokes-only (R5)  {fmt(r['strokes_only_round5'])}; McNemar vs original {mc(r['strokes_only_round5']['mcnemar_vs_original'])}",
                  f"      strokes-only v2    {fmt(r['strokes_only_v2'])}; McNemar vs original {mc(r['strokes_only_v2']['mcnemar_vs_original'])}"]
        for k in ("meander", "spiral", "fusion"):
            e = h72["external"][k]
            L.append(f"  external {k} strokes-only v2: {fmt(e['all'])}; white-paper spec "
                     f"{e['specificity_white_paper']['tn']}/{e['specificity_white_paper']['n_healthy']}, HandPD-style spec "
                     f"{e['specificity_handpd_style']['tn']}/{e['specificity_handpd_style']['n_healthy']}")
    L += ["", f"H7.3 NESTED BACKBONE SELECTION on strokes-only input ({h73['meander']['input']}); "
          "candidates B0 / EfficientNetV2-S / ConvNeXt-T / mean log-odds"]
    for c in IMAGE_COHORTS:
        r = h73[c]
        L += [f"  {NAME[c]}: picks in 15 outer folds {r['selected_counts']}",
              f"      SELECTED          {fmt(r['selected'])}; McNemar vs B0 candidate {mc(r['selected']['mcnemar_vs_b0_candidate'])}"]
        for k in CANDIDATES:
            L.append(f"      {k:17s} {fmt(r[k])}  [{NOTE}]")
    f = h73["fusion"]
    L += ["  HandPD fusion (meander + spiral, mean subject log-odds per repeat):",
          f"      SELECTED          {fmt(f['selected'])}"]
    for k in CANDIDATES:
        L.append(f"      {k:17s} {fmt(f[k])}  [{NOTE}]")
    r6h3 = {c: r6.load(f"h3_{c}") for c in IMAGE_COHORTS + ("fusion",)}
    L += ["  Reference, Round 6 H3 model A (B0) on the same strokes-only input, threshold 0.5:"]
    for c in IMAGE_COHORTS + ("fusion",):
        L.append(f"      {NAME[c]}: {fmt(r6h3[c]['strokes_only'])}")
    L += ["", "FIGURE: results_cv/fig_r7_strokes_only_v2.png"]
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def figure(qc, h73):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    plt.rcParams["font.family"] = "DejaVu Sans"
    tab = plt.get_cmap("tab10").colors
    _hp, ext, styles, _a = handpd_and_external()
    fig = plt.figure(figsize=(11, 9.5))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.3])
    picks = []
    for kind, cohort in (("meander", "meander"), ("spiral", "handpd_spiral")):
        d = load_cohort(cohort)
        picks.append((f"HandPD {kind}", d["paths"][0],
                      os.path.join(VARIANT_ROOT_R7, cohort, "strokes_only_v2",
                                   f"0000_{os.path.splitext(os.path.basename(d['paths'][0]))[0]}.png")))
        i = next(i for i, g in enumerate(ext[kind]["g"]) if styles[g] == "white_paper")
        p = ext[kind]["paths"][i]
        picks.append((f"NewHandPD {kind}, white paper", p,
                      os.path.join(VARIANT_ROOT_R7, f"newhandpd_{kind}", "strokes_only_v2",
                                   f"{i:04d}_{os.path.splitext(os.path.basename(p))[0]}.png")))
    for j, (title, orig, v2) in enumerate(picks):
        for i, (img, t) in enumerate(((orig, "original"), (v2, "strokes-only v2"))):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(Image.open(img).convert("RGB").resize((224, 224)))
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{title}: {t}", fontsize=7)
    ax = fig.add_subplot(gs[2, :2])
    labels, v2, r5 = [], [], []
    for kind, cohort in (("meander", "meander"), ("spiral", "handpd_spiral")):
        for lab, d in ((f"HandPD\n{kind}", qc["cohorts"][cohort]),
                       (f"NewHandPD\n{kind}\nHandPD-style", qc["newhandpd"][kind]["handpd_style"]),
                       (f"NewHandPD\n{kind}\nwhite paper", qc["newhandpd"][kind]["white_paper"])):
            labels.append(lab); v2.append(d["v2"]["mean"]); r5.append(d["round5_mask"]["mean"])
    x = np.arange(len(labels))
    ax.bar(x - 0.2, r5, 0.4, color=tab[7], label="Round 5 mask", zorder=2)
    ax.bar(x + 0.2, v2, 0.4, color=tab[0], label="ink mask v2", zorder=2)
    for k, idx in enumerate((0, 3)):
        ref = v2[idx]
        for f in (QC_LOW, QC_HIGH):
            ax.hlines(f * ref, idx - 0.45, idx + 2.45, color=tab[2], linestyle="--", linewidth=1, zorder=1,
                      label="QC limits: 0.5x and 2x HandPD v2" if (k == 0 and f == QC_LOW) else None)
    ax.set_xticks(x, labels, fontsize=6)
    ax.set_ylabel("Mean ink coverage")
    ax.set_title(f"H7.1 ink mask v2 QC: {'PASSED' if qc['pass'] else 'FAILED'}", fontsize=9)
    ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=False)
    ax = fig.add_subplot(gs[2, 2:])
    cohorts = IMAGE_COHORTS + ("fusion",)
    series = [(k, k) for k in CANDIDATES] + [("selected", "SELECTED (nested)")]
    w = 0.8 / len(series)
    for s, (key, lab) in enumerate(series):
        blocks = [h73[c][key] for c in cohorts]
        v = np.array([b["auc"] for b in blocks])
        err = np.array([[b["auc"] - b["auc_ci"][0], b["auc_ci"][1] - b["auc"]] for b in blocks]).T
        ax.bar(np.arange(len(cohorts)) + (s - (len(series) - 1) / 2) * w, v, w, yerr=err, capsize=1.5,
               color=tab[3] if key == "selected" else (tab[4] if key == "mean_logodds" else tab[s]), label=lab)
    ax.axhline(0.5, color="grey", linestyle=":", linewidth=1)
    ax.set_xticks(np.arange(len(cohorts)), [NAME[c].replace(" ", "\n") for c in cohorts], fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Subject-level AUC (95% CI)", fontsize=8)
    ax.set_title(f"H7.3 strokes-only ({h73['meander']['input']}): candidates (not selection-free) and selected", fontsize=8)
    ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG, dpi=600)
    plt.close(fig)


def main():
    for p in (SUMMARY, METRICS, FIG):
        if os.path.exists(p):
            sys.exit(f"refusing to overwrite {p}")
    qc, h72 = load("h71_qc"), load("h72")
    h73 = {c: load(f"h73_{c}") for c in IMAGE_COHORTS}
    h73["fusion"] = load("h73_fusion")
    write(qc, h72, h73)
    figure(qc, h73)
    with open(METRICS, "w", encoding="utf-8") as fh:
        json.dump({"provenance": provenance()[3:14], "h71_qc": qc, "h72": h72, "h73": h73,
                   "partial_dir": PARTIAL}, fh, indent=1, default=r6._default)
    with open(SUMMARY, encoding="utf-8") as fh:
        print(fh.read())


if __name__ == "__main__":
    main()
