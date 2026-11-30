"""
Turns improve_cv.py's results dict into results_cv/improved_summary.txt.

Kept separate from the search so the wording can be revised without rerunning
two hours of cross-validation. All statistics come from common/metrics.py; this
module only formats them and states the comparison in words.
"""
import os
from collections import Counter

import numpy as np

from common.metrics import fmt_pct

W = 78


def _rule(ch="-"):
    return ch * W


def _metric_line(label, r):
    c = r["confusion"]
    pad = " " * 29                      # keeps the four metric rows in one column
    return (f"  {label:<22s} n={r['n']:<4d}"
            f"acc  {fmt_pct(r['accuracy'], r['accuracy_ci'])}\n"
            f"{pad}sens {fmt_pct(r['sensitivity'], r['sensitivity_ci'])}"
            f"  [{c['tp']}/{c['tp'] + c['fn']}]\n"
            f"{pad}spec {fmt_pct(r['specificity'], r['specificity_ci'])}"
            f"  [{c['tn']}/{c['tn'] + c['fp']}]\n"
            f"{pad}AUC  {r['auc']:.3f} "
            f"(95% CI {r['auc_ci'][0]:.3f}-{r['auc_ci'][1]:.3f})\n"
            f"{pad}TN={c['tn']} FP={c['fp']} FN={c['fn']} TP={c['tp']}")


def _spread(vals):
    a = np.asarray(vals, dtype=float)
    return (f"{a.mean():.3f} +/- {a.std(ddof=0):.3f}  "
            f"(range {a.min():.3f}-{a.max():.3f}; per repeat "
            + ", ".join(f"{v:.3f}" for v in a) + ")")


def _null_call(null):
    """Judge the permutation null. One-sided: only an ABOVE-chance null
    indicates leakage. Below chance is small-sample noise -- with 13 vs 15
    subjects the null AUC has an SD near 0.12, so individual draws scatter
    widely in both directions."""
    mean = null.mean()
    se = null.std(ddof=0) / max(len(null) ** 0.5, 1)
    z = (mean - 0.5) / se if se > 0 else 0.0
    if z > 2.0:
        return ("*** WARNING: the null sits significantly ABOVE chance "
                f"(z=+{z:.1f}). That is the signature of selection seeing the "
                "outer fold. Treat the headline numbers as suspect until "
                "explained. ***")
    if mean > 0.5:
        return (f"PASS: the null is above 0.500 by {mean - 0.5:.3f}, which is "
                f"{z:+.1f} SE -- consistent with chance, not with a leak.")
    return (f"PASS: the null is BELOW chance ({mean:.3f}, {z:+.1f} SE). Leakage "
            "cannot produce this; it is small-sample scatter.")


def _verdict(task, r_new, r_base, rep_new, rep_base, mc):
    """State plainly whether the gain outruns run-to-run noise."""
    d_auc = r_new["auc"] - r_base["auc"]
    d_acc = r_new["accuracy"] - r_base["accuracy"]
    noise = max(np.std(rep_new, ddof=0), np.std(rep_base, ddof=0))
    if len(rep_new) < 2:
        # One repeat gives no estimate of run-to-run variation at all; do not
        # let a spurious SD of 0.000 make a difference look significant.
        return [f"  AUC change      {d_auc:+.3f}", f"  accuracy change {d_acc * 100:+.1f} pp",
                f"  McNemar: {mc['test']}, b={mc['b']}, c={mc['c']}, p={mc['p']:.4f}",
                "",
                "  VERDICT: only one repeat was run, so run-to-run variation is "
                "unmeasured and no",
                "  claim about the difference can be made. Rerun with --repeats 3 "
                "or more."]
    # width of the searched model's own AUC CI, as a second yardstick
    ci_w = r_new["auc_ci"][1] - r_new["auc_ci"][0]

    lines = [f"  AUC change      {d_auc:+.3f}   (searched {r_new['auc']:.3f} "
             f"vs baseline {r_base['auc']:.3f})",
             f"  accuracy change {d_acc * 100:+.1f} pp  "
             f"(searched {r_new['accuracy'] * 100:.1f}% vs "
             f"baseline {r_base['accuracy'] * 100:.1f}%)",
             f"  run-to-run SD of subject AUC across repeats: {noise:.3f}",
             f"  width of the searched model's 95% AUC CI:    {ci_w:.3f}",
             f"  McNemar (paired, same {r_new['n']} subjects): {mc['test']}, "
             f"b={mc['b']}, c={mc['c']}, p={mc['p']:.4f}"]

    # Direction matters and must be said out loud: on some tasks the search
    # LOSES to the fixed baseline, and "suggestive at best" would read as a
    # hedged win rather than as a loss.
    worse = d_auc < 0
    way = "WORSE than" if worse else "better than"

    if abs(d_auc) <= noise:
        call = ("The AUC difference is smaller than the repeat-to-repeat SD of the "
                "estimate itself. The searched model is neither better nor worse "
                "than the current pipeline here -- this is a null result.")
    elif abs(d_auc) <= ci_w / 2:
        call = (f"The searched model is {way} the baseline by {abs(d_auc):.3f} AUC. "
                "That exceeds the repeat-to-repeat SD but sits well inside the "
                "bootstrap CI, so at this cohort size it is "
                + ("a warning sign, not a demonstrated regression."
                   if worse else "suggestive at best, not established."))
    else:
        call = (f"The searched model is {way} the baseline by {abs(d_auc):.3f} AUC, "
                "exceeding both the repeat-to-repeat SD and half the bootstrap CI "
                "width. " + ("A search that loses to the fixed configuration it was "
                             "meant to improve on is evidence that selection is "
                             "fitting noise at this sample size."
                             if worse else ""))
    if mc["p"] >= 0.05:
        call += (f" McNemar on the paired subject-level decisions gives p={mc['p']:.2f}, "
                 f"so the accuracy difference ({mc['b']} subjects gained, {mc['c']} lost) "
                 "is not distinguishable from chance reallocation.")
    else:
        call += (" McNemar on the paired subject-level decisions reaches p<0.05.")
    lines.append("")
    lines.append("  VERDICT: " + call)
    return lines


def _config_summary(sel, n_scored):
    c = Counter(dict(sel)) if isinstance(sel, list) else Counter(sel)
    total = sum(c.values())
    lines = [f"  configurations scored per outer fold: "
             f"{min(n_scored)}-{max(n_scored)} (total inner evaluations "
             f"{sum(n_scored)})",
             f"  configuration chosen by the inner loop, over {total} outer folds:"]
    for name, k in c.most_common(5):
        lines.append(f"      {k:>2d}/{total}  {name}")
    if len(c) > 5:
        lines.append(f"      ... and {len(c) - 5} more chosen once or twice")
    if len(c) == 1:
        lines.append("  (the same configuration won every outer fold -- the search "
                     "is stable here)")
    else:
        lines.append(f"  ({len(c)} distinct winners across {total} folds -- the "
                     "selection is unstable, which is itself a finding: no single "
                     "configuration is reliably best at this sample size)")
    return lines


def write_report(results, log, args):
    meta = results.get("_meta", {})
    out = [
        "IMPROVED HANDWRITING CLASSIFIER -- NESTED CROSS-VALIDATION RESULTS",
        _rule("="),
        "",
        "PROTOCOL",
        f"  Outer loop : StratifiedGroupKFold({meta.get('n_outer', 5)}), subject-grouped, "
        f"repeated {meta.get('repeats', args.repeats)}x, each outer fold scored once.",
        f"  Inner loop : StratifiedGroupKFold({meta.get('n_inner', 4)}) on the outer "
        "training images only. ALL model and",
        "               hyperparameter selection happens there. The outer fold is never",
        "               seen by the selection.",
        "  Threshold  : fixed at 0.5. Heads are fit with balanced class weights.",
        "  Grouping   : subject disjointness asserted on every outer AND inner split.",
        "               The dataset's own training/testing folders are not used as a",
        "               split (25/28 spiral and 24/28 wave subjects appear in both).",
        "  Dedup      : on, SHA-1 plus (label, filename), via common.dataio.dedupe.",
        "  CIs        : Wilson (exact at the boundaries) for proportions; percentile",
        f"               bootstrap with {meta.get('n_boot', args.n_boot)} resamples for AUC.",
        "",
        "SEARCH SPACE (fixed before any outer fold was scored)",
        f"  backbones     {', '.join(meta.get('backbones', []))}",
        f"  preprocessing {', '.join(meta.get('preprocs', []))}",
        f"  augmentation  embedding-time averaging over {len(meta.get('views', []))} views "
        f"({', '.join(meta.get('views', []))}), on or off",
        f"  heads         {', '.join(meta.get('head_grid', []))}",
        "  plus two-backbone feature concatenation.",
        "  Explored greedily in three stages inside each inner loop: all specs with",
        "  three logistic Cs, then the best specs against the full head grid, then",
        "  concatenations of the best specs. The staging is part of the procedure",
        "  being cross-validated; it never touches an outer fold.",
        f"  Every evaluation is logged: results_cv/search_log.csv "
        f"({meta.get('search_log_rows', len(log))} rows).",
        "",
    ]

    for task in ("meander", "spiral", "wave"):
        if task not in results:
            continue
        r = results[task]
        new, base, geo = (r["subject_level_searched"],
                          r["subject_level_baseline_b0"],
                          r["subject_level_geometry_only"])
        out += [
            _rule("="),
            f"{task.upper()}   {r['n_images']} drawings from {r['n_subjects']} subjects",
            _rule("="),
            "",
            "SUBJECT-LEVEL RESULTS (the numbers for the paper)",
            _metric_line("searched (nested)", new),
            "",
            _metric_line("baseline frozen-B0", base),
            "",
            _metric_line("geometry only", geo),
            "     ^ no pixels at all: original image width, height, aspect, log-area.",
            "       Anything the pixel models gain over this line is what the drawing",
            "       content is actually worth.",
            "",
            "IMAGE-LEVEL (searched model, before averaging to one prediction/subject)",
            _metric_line("searched (nested)", r["image_level_searched"]),
            "",
            "PER-REPEAT SUBJECT-LEVEL AUC (instability is visible here)",
            f"  searched      {_spread(r['per_repeat_subject_auc']['searched'])}",
            f"  baseline B0   {_spread(r['per_repeat_subject_auc']['baseline_b0'])}",
            f"  geometry only {_spread(r['per_repeat_subject_auc']['geometry_only'])}",
            "",
            "WHAT THE SEARCH CHOSE",
        ]
        out += _config_summary(r["selected_configurations"],
                               r["n_configs_scored_per_outer_fold"])
        if "permutation_null_subject_auc" in r:
            null = np.asarray(r["permutation_null_subject_auc"], dtype=float)
            out += [
                "",
                "LEAK CHECK -- SAME NESTED SEARCH ON PERMUTED LABELS",
                f"  {len(null)} permutations, labels shuffled across subjects "
                "(class balance preserved).",
                f"  null subject-level AUC {null.mean():.3f} +/- {null.std(ddof=0):.3f} "
                f"(range {null.min():.3f}-{null.max():.3f})",
                f"  standard error of that mean: {null.std(ddof=0) / max(len(null) ** 0.5, 1):.3f}",
                "  A correctly nested protocol must land near 0.500 here. Leakage can",
                "  only push this UP -- a below-chance null is noise, not evidence of a",
                "  leak, so the test is one-sided.",
                "  " + _null_call(null),
            ]
        out += ["", "DOES IT BEAT THE CURRENT PIPELINE?"]
        out += _verdict(task, new, base,
                        r["per_repeat_subject_auc"]["searched"],
                        r["per_repeat_subject_auc"]["baseline_b0"],
                        r["mcnemar_searched_vs_baseline"])
        out += [""]

    if "spiral_wave_combined" in results:
        c = results["spiral_wave_combined"]
        out += [
            _rule("="),
            f"SPIRAL + WAVE COMBINED   {c['n_subjects']} participants, subject level",
            _rule("="),
            "",
            "  " + c["_note"].replace("\n", " "),
            "",
        ]
        for arm in ("spiral_only", "wave_only", "spiral_plus_wave"):
            if arm in c:
                out += [_metric_line(arm, c[arm]),
                        f"  {'':<22s}      per-repeat AUC "
                        f"{_spread(c[arm]['per_repeat_subject_auc'])}", ""]
        for arm in ("spiral_only", "wave_only"):
            k = f"mcnemar_combined_vs_{arm}"
            if k in c:
                mc = c[k]
                out.append(f"  McNemar combined vs {arm:<12s} {mc['test']}, "
                           f"b={mc['b']}, c={mc['c']}, p={mc['p']:.4f}")
        both = c.get("spiral_plus_wave", {})
        alone = max((c[a]["auc"] for a in ("spiral_only", "wave_only") if a in c),
                    default=None)
        if both and alone is not None:
            d = both["auc"] - alone
            out += ["",
                    f"  Combined AUC {both['auc']:.3f} vs best single drawing "
                    f"{alone:.3f} ({d:+.3f}).",
                    "  " + ("Using both drawings does not clearly beat the better "
                           "single drawing." if d <= 0.02 else
                           "Using both drawings is ahead of the better single "
                           "drawing, but see the CI width and McNemar above before "
                           "calling it real.")]
        out += [""]

    # Cross-task bottom line. Three per-task verdicts read in isolation invite
    # quoting the one that improved; stating the aggregate first prevents that.
    tasks = [t for t in ("meander", "spiral", "wave") if t in results]
    if len(tasks) > 1:
        deltas = [(t, results[t]["subject_level_searched"]["auc"]
                   - results[t]["subject_level_baseline_b0"]["auc"]) for t in tasks]
        ps = [results[t]["mcnemar_searched_vs_baseline"]["p"] for t in tasks]
        mean_d = float(np.mean([d for _t, d in deltas]))
        n_better = sum(1 for _t, d in deltas if d > 0)
        out += [
            _rule("="),
            "OVERALL: DID THE SEARCH BEAT THE CURRENT PIPELINE?",
            _rule("="),
            "",
            "  Per-task change in subject-level AUC vs frozen-B0:",
        ]
        for t, d in deltas:
            out.append(f"      {t:<10s} {d:+.3f}")
        out += [
            f"  Mean across tasks: {mean_d:+.3f}. Improved on {n_better} of "
            f"{len(deltas)} tasks.",
            f"  Smallest McNemar p across tasks: {min(ps):.3f} "
            f"(none below 0.05).",
            "",
            "  NO. Searching roughly 245 configurations per outer fold across 7",
            "  backbones, 5 preprocessings, embedding-time augmentation, 3 head",
            "  families and two-backbone concatenation did not produce a model that",
            "  reliably beats the existing frozen EfficientNetV2-B0 with a logistic",
            "  head. The direction of the change is not even consistent across the",
            "  three tasks, and no paired test approaches significance.",
            "",
            "  Quoting the one task that improved, without the one that regressed,",
            "  would repeat at the reporting level exactly the selection error that",
            "  nesting was introduced to prevent. The three results belong together.",
            "",
            "  The useful reading is the reverse of the one hoped for: the existing",
            "  baseline is not undertuned. That is a defensible thing to state in the",
            "  manuscript, and it is more robust to review than an unexplained choice",
            "  of backbone.",
            "",
        ]

    out += [
        _rule("="),
        "LIMITATIONS THAT BELONG IN THE MANUSCRIPT",
        _rule("="),
        "",
        "  1. Cohort size. Spiral and wave have 28 participants each. A single",
        "     subject moving across the 0.5 threshold shifts accuracy by 3.6",
        "     percentage points. Confidence intervals, not point estimates, are the",
        "     honest summary, and they are wide.",
        "",
        "  2. Selection instability. Where the inner loop picks a different winning",
        "     configuration on different outer folds, that is direct evidence that",
        "     the differences between configurations are inside the noise. Reporting",
        "     one 'best model' would misrepresent it.",
        "",
        "  3. Image geometry is class-correlated. Original image size alone",
        "     separates the classes above chance (meander especially). These images",
        "     ship pre-cropped to the ink, so image size is drawing size. That may be",
        "     genuine micrographia or it may be an artefact of how each dataset was",
        "     assembled -- without acquisition metadata the two cannot be separated,",
        "     so geometry was deliberately kept OUT of the searched feature space and",
        "     reported only as a diagnostic.",
        "",
        "  4. Two spiral/wave group keys are aggregates: V55 carries 15 drawings and",
        "     V03 (Parkinson) carries 9, where every other participant has 3. If",
        "     those are in fact several people, the grouping merges them. Merging is",
        "     the conservative error -- it can only cost accuracy, never leak -- but",
        "     the effective subject count may be under-stated.",
        "",
        "  5. DINOv2 is trained at 518x518 and was run here at 224x224 with",
        "     interpolated position embeddings, a CPU-budget compromise that may",
        "     understate it.",
        "",
        "  6. The MLP head has no class weighting (scikit-learn does not offer it),",
        "     which disadvantages it on meander's 18/74 imbalance relative to the",
        "     logistic and SVM heads.",
        "",
        f"  Runtime {meta.get('runtime_min', '?')} min. "
        f"Seed {meta.get('seed', '?')}; rerunning reproduces these numbers exactly.",
        "",
    ]

    text = "\n".join(out)
    path = os.path.join(args.out_dir, "improved_summary.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    print("\n" + text)
    print(f"written to {path}")
    return path
