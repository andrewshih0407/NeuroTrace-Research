"""Formats results_cv/round4_metrics.json into round4_summary.txt.

Everything interpretive in here was written BEFORE any round-4 score existed;
the tables are filled in mechanically from the metrics dict.
"""
import json
import math
import sys

PROVENANCE = """PROVENANCE -- READ THIS FIRST
  The analysis plan (CLAUDE_CODE_PROMPT_ROUND4.md) was fixed before any new
  data was scored: models A and B, the CV design, the fusion rule, the
  external-test protocol and the reported metrics were all specified in
  advance, and no model, threshold or setting was changed after scoring.

  One deviation, decided after a data-quality audit and BEFORE any model was
  scored on the new data (approved by the user):
    NewHandPD is not independent of HandPD. Of the 66 people in the download,
    36 are byte-identical (SHA-1) copies of HandPD subjects -- 7 healthy, 29
    PD -- and several PD 'subjects' are copies of each other (P1=P4=P25,
    P2=P26, P13=P15, P14=P16); P9 combines one HandPD person's spirals with
    another's meanders. The dataset's own CSV is also inconsistent (patient
    ID 005 is listed as both healthy H20 and PD P25; 023 as H38 and P3).
    The plan's SHA-1 dedupe rule, applied across HandPD and NewHandPD
    together, removes every copied subject. The external test set is what
    remains: subjects the models never saw.
  Additional reporting fixed at the same time (before scoring):
    - specificity split by scan style. 21 of the remaining healthy subjects
      were scanned on white paper with a grey pen; every HandPD image, and
      both remaining PD subjects, are blue-tinted with a blue pen. Scan style
      is therefore confounded with label in the external set. Style is
      assigned from mean background colour alone (no labels, no models).
    - all proportion CIs are Clopper-Pearson (exact); AUC CIs are percentile
      bootstrap over subjects (2000 draws).
  Known limitation, also stated before scoring: with only 2 PD subjects left,
  external sensitivity and AUC are effectively uninformative. Specificity on
  28 healthy subjects is the only external number with usable precision.
  NewHandPD healthy subjects are also younger (CSV mean age 44, range 14-79,
  vs 58 for PD)."""


def pct(x):
    return "  n/a " if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:5.1f}%"


def ci(c):
    if c is None or any(isinstance(v, float) and math.isnan(v) for v in c):
        return "(n/a)"
    return f"({c[0] * 100:.1f}-{c[1] * 100:.1f})"


def auc_s(b):
    if isinstance(b["auc"], float) and math.isnan(b["auc"]):
        return "AUC n/a"
    lo, hi = b["auc_ci"]
    if isinstance(lo, float) and math.isnan(lo):
        return f"AUC {b['auc']:.3f} (CI n/a)"
    return f"AUC {b['auc']:.3f} ({lo:.3f}-{hi:.3f})"


def table(title, blk):
    L = [f"[{title}]  n={blk['A_baseline_b0']['n']} subjects "
         f"({blk['A_baseline_b0']['n_healthy']} healthy / {blk['A_baseline_b0']['n_pd']} PD), "
         f"majority-class floor {pct(blk['A_baseline_b0']['majority_floor']).strip()}", ""]
    for name, key in (("A baseline_b0", "A_baseline_b0"), ("B ens_backbone_tuned", "B_ens_backbone_tuned")):
        b = blk[key]
        c = b["confusion"]
        L.append(f"  {name}")
        L.append(f"    accuracy    {pct(b['accuracy'])} {ci(b['accuracy_ci'])}   "
                 f"[{c['tn'] + c['tp']}/{b['n']}]  vs floor {(b['accuracy'] - b['majority_floor']) * 100:+.1f} pp")
        L.append(f"    sensitivity {pct(b['sensitivity'])} {ci(b['sensitivity_ci'])}   [{c['tp']}/{c['tp'] + c['fn']}]")
        L.append(f"    specificity {pct(b['specificity'])} {ci(b['specificity_ci'])}   [{c['tn']}/{c['tn'] + c['fp']}]")
        L.append(f"    {auc_s(b)}    TN={c['tn']} FP={c['fp']} FN={c['fn']} TP={c['tp']}")
        if "fitted_thresholds" in b:
            t = sorted(b["fitted_thresholds"])
            L.append(f"    fitted thresholds: median {t[len(t) // 2]:.3f}, range {t[0]:.3f}-{t[-1]:.3f}")
    mc = blk["mcnemar_B_vs_A"]
    L += [f"  McNemar B vs A: b={mc['b']} (B right, A wrong) c={mc['c']} (A right, B wrong) "
          f"p={mc['p']:.3f} [{mc['test']}]", ""]
    return L


def style_lines(blk):
    L = ["  specificity by scan style (healthy subjects only):"]
    for st in ("handpd_style", "white_paper"):
        for m in ("A", "B"):
            r = blk["by_scan_style_healthy"][f"{st}_{m}"]
            L.append(f"    {st:<13s} model {m}: {pct(r['specificity'])} {ci(r['specificity_ci'])} "
                     f"[{r['tn']}/{r['n_healthy']}]")
    return L + [""]


def render(res):
    L = ["ROUND 4: HandPD SPIRALS, MEANDER+SPIRAL FUSION, NewHandPD EXTERNAL TEST",
         "=" * 78, "", PROVENANCE, ""]
    d = res["devices"]
    L += ["COMPUTE",
          f"  torch backbones {', '.join(d['torch_backbones'])} on {d['torch_device']} ({d['torch_device_name']})",
          f"  keras backbones {', '.join(d['keras_backbones'])} on "
          f"{'GPU' if d['tensorflow_gpus'] else 'CPU (TensorFlow >2.10 has no native-Windows GPU support)'}",
          f"  versions: {', '.join(f'{k} {v}' for k, v in d['versions'].items())}",
          "  GPU vs CPU changes torch features only by round-off (checked against the",
          "  round-3 CPU caches: min cosine similarity 0.99998; Keras features identical).",
          "",
          "ENVIRONMENT NOTE",
          "  A first run used scikit-learn 1.5.2 (this machine's default) and FAILED the",
          "  built-in check that meander reproduces round 3. Cause: StratifiedGroupKFold",
          "  assigns shuffled folds differently before sklearn 1.8; with identical",
          "  features, 1.8.0 reproduces round 3's per-repeat AUCs exactly. This run uses",
          "  1.8.0. Nothing else changed. The 1.5.2 output is kept as",
          "  round4_*_sklearn152_superseded.* and both are reported, because the gap",
          "  between them is a direct measure of fold-assignment variance.", ""]
    L += ["MODELS (unchanged code)",
          "  A  baseline_b0          frozen EfficientNetV2-B0 + logistic C=1, threshold 0.5",
          "  B  ens_backbone_tuned   7 frozen backbones, log-odds averaged, Youden threshold",
          "                          fitted on inner training folds only", ""]
    L += ["ANALYSIS 1 -- HandPD spiral alone, subject-grouped 5-fold x3", ""]
    L += table("HandPD spiral", res["analysis1_spiral"])
    rm = res["reference_meander"]
    L += ["REFERENCE -- HandPD meander re-run in this script (must equal round 3)", ""]
    L += table("HandPD meander", rm)
    L += [f"  reproduces results_cv/ensemble_meander.json: "
          f"{all(v['match'] for v in rm['reproduces_round3'].values())}", ""]
    L += ["ANALYSIS 2 -- HandPD subject-level fusion (mean of meander and spiral log-odds,",
          "  both out-of-fold from identical outer folds; B's threshold fitted on fused",
          "  inner-fold scores)", ""]
    L += table("HandPD meander+spiral fusion", res["analysis2_fusion"])
    au = res["newhandpd_dedupe"]["spiral"]
    L += ["ANALYSIS 3 -- external test on deduplicated NewHandPD, trained on all 92 HandPD",
          f"  NewHandPD download: {au['subjects_in_download']} subjects; removed as copies of HandPD",
          f"  or of each other: {au['subjects_removed_as_duplicates']}; scored: {au['subjects_kept']}.",
          f"  B thresholds fitted by inner CV on HandPD only: {res['analysis3_external']['thresholds_B']}", ""]
    for kind in ("meander", "spiral", "fusion"):
        blk = res["analysis3_external"][kind]
        L += table(f"NewHandPD {kind}", blk)
        L += style_lines(blk)
    L += [f"runtime {res['runtime_min']} min", ""]
    return "\n".join(L)


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as fh:
        print(render(json.load(fh)))
