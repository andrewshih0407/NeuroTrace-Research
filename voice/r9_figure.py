"""Round 9 figure: fig_r9_external.png in voice_audit/results. Left: ROC of E1 (frozen KCL reading model on
Italian PD vs elderly controls, 16 kHz) with a 95% person-bootstrap band. Right: AUC of every Round 9 analysis
next to the post-hoc silence-only diagnostic, which shows that within-Italian CV is session-confounded.
Built from saved Round 9 outputs; nothing is refit. Refuses to overwrite."""
import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CKPT, RESULTS  # noqa: E402

OUT = RESULTS / "fig_r9_external.png"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
TAB = plt.get_cmap("tab10").colors


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    probs = json.loads((CKPT / "round9" / "person_probs.json").read_text(encoding="utf-8"))
    e1 = probs["E1_primary_reading_PD_vs_EHC_16k"]
    y = np.array([lab == "PD" for lab in e1["labels"]], int)
    p = np.asarray(e1["p"], float)
    met = json.loads((RESULTS / "round9_external_metrics.json").read_text(encoding="utf-8"))
    sil = (RESULTS / "round9_silence_diagnostic.txt").read_text(encoding="utf-8")
    sil_auc = {k: float(v) for k, v in re.findall(r"^(reading|vowel_a): .*?AUC ([0-9.]+)", sil, re.M)}
    rng = np.random.default_rng(7)
    grid = np.linspace(0, 1, 101)
    curves = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            f, t, _ = roc_curve(y[i], p[i])
            curves.append(np.interp(grid, f, t))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.35]})
    f, t, _ = roc_curve(y, p)
    a.fill_between(grid, np.percentile(curves, 2.5, axis=0), np.percentile(curves, 97.5, axis=0), color=TAB[1], alpha=0.2)
    a.plot(f, t, color=TAB[1], lw=2)
    m1 = met["E1_primary_reading_PD_vs_EHC_16k"]
    a.plot(1 - m1["specificity"], m1["sensitivity"], "o", color="black")
    a.plot([0, 1], [0, 1], ":", color="grey")
    a.set(xlabel="1 - specificity", ylabel="sensitivity", xlim=(0, 1), ylim=(0, 1.01),
          title="E1 external test: frozen English (KCL) reading model\non Italian PD vs elderly controls (16 kHz)")
    a.text(0.97, 0.05, f"AUC {m1['auc']:.3f} [{m1['auc_ci'][0]:.2f}, {m1['auc_ci'][1]:.2f}]\n"
           f"acc {m1['accuracy']:.3f} at 0.5 (sens {m1['sensitivity']:.2f}, spec {m1['specificity']:.2f})\n"
           f"n = {m1['n_persons']} (17 PD / 21 HC)", ha="right", va="bottom", transform=a.transAxes, fontsize=8)
    bars = [("E1 frozen KCL reading\n(external, primary)", m1["auc"], TAB[1]),
            ("E4a frozen /a/ model\n(external)", met["E4a_frozen_figshare_a_to_italian_a_16k"]["auc"], TAB[1]),
            ("E3 reading duration\nonly (Italian CV)", met["E3_stopwatch_baseline_reading_16k"]["auc"], TAB[7]),
            ("E2 Italian-only CV\nreading", met["E2_internal_cv_reading_16k"]["auc"], TAB[3]),
            ("SILENCE ONLY\nreading (post hoc)", sil_auc["reading"], TAB[3]),
            ("E4b Italian-only CV\n/a/", met["E4b_internal_cv_italian_a_16k"]["auc"], TAB[3]),
            ("SILENCE ONLY\n/a/ (post hoc)", sil_auc["vowel_a"], TAB[3])]
    xs = np.arange(len(bars))
    b.bar(xs, [v for _, v, _ in bars], color=[c for *_, c in bars])
    for x, (_, v, _c) in zip(xs, bars):
        b.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    b.axhline(0.5, color="black", ls=":", lw=1)
    b.set_xticks(xs, [n.replace("\n", " ") for n, _, _ in bars], fontsize=7, rotation=35, ha="right")
    b.set(ylim=(0, 1.1), ylabel="person-level AUC",
          title="Within-Italian CV is not valid: silence alone (no speech)\nseparates the groups, so it measures recording sessions")
    fig.tight_layout()
    fig.savefig(OUT, dpi=600)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
