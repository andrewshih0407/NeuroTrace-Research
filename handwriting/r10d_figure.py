"""
NeuroTrace Round 10d figure + POST-HOC rendering sensitivity (written 2026-11-30 AFTER the pre-registered Round 10d
result was known; the sensitivity check is EXPLORATORY and must be labelled so in the paper).

SENSITIVITY: the pre-registered run drew UCI spirals with line thickness T = 4 (chosen label-free). Here the same
frozen Zham spiral model scores the primary cohort (25 PD / 15 HC, static spiral) drawn with T in {2, 3, 5, 6}.
Purpose: show whether the external AUC depends on that one rendering choice. No result here replaces the primary.

FIGURE fig_p10_uci_external.png (4 panels): (a) example rendered spirals, 3 HC and 3 PD (first files in sorted
order, no selection by score); (b) ROC curves of the 3 pre-registered analyses; (c) person scores by group with the
0.5 threshold (primary); (d) AUC with 95% CI vs line thickness (T = 4 marked as pre-registered).
Outputs results_cv/round10d_uci_sensitivity.json and results_cv/paper/fig_p10_uci_external.png (never overwritten).
USAGE  python r10d_figure.py
"""
import json
import os

import numpy as np
from PIL import Image
from sklearn.metrics import roc_curve

import r10d_uci_spiral as R

SENS = os.path.join("results_cv", "round10d_uci_sensitivity.json")
FIG = os.path.join("results_cv", "paper", "fig_p10_uci_external.png")
T_SENS = (2, 3, 5, 6)
LABELS = {"primary_static_hw": "static, 25 PD / 15 HC (primary)",
          "secondary_dynamic_hw": "dynamic, 25 PD / 15 HC",
          "secondary_static_allpd": "static, 61 PD / 15 HC"}


def is_hc(name):
    return name.startswith("C_")


def sensitivity(primary_t):
    if os.path.exists(SENS):
        with open(SENS, encoding="utf-8") as fh:
            return json.load(fh)
    hc, pd1, _pd2 = R.person_files()
    zfeats, zy, sel, _ = R.frozen_model()
    out = {"note": "POST-HOC exploratory; primary result uses T = %d" % primary_t, "selected": sel, "by_T": {}}
    for t in T_SENS:
        paths, kept, _drop = R.save_strokes(hc + pd1, 0, t, "static")
        y = np.array([0 if f"{os.sep}control{os.sep}" in f else 1 for f in kept])
        p = R.predict(zfeats, zy, sel, R.external_feats(f"sens_T{t}", paths))
        m = R.metrics(y, p)
        out["by_T"][str(t)] = {k: m[k] for k in ("auc", "auc_ci", "mw_p_one_sided", "acc", "sens", "spec")}
        print(f"T={t}: AUC {m['auc']:.3f} [{m['auc_ci'][0]:.3f}, {m['auc_ci'][1]:.3f}], acc {m['acc']:.3f}",
              flush=True)
    with open(SENS, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


def panel_examples(ax, t):
    d = os.path.join(R.RENDER, f"static_T{t}")
    names = sorted(os.listdir(d))
    hc = [n for n in names if is_hc(n)][:3]
    pdn = [n for n in names if n.startswith("P_")][:3]
    tiles = [np.asarray(Image.open(os.path.join(d, n)).convert("L")) for n in hc + pdn]
    pad = [np.pad(x, 4, constant_values=160) for x in tiles]
    grid = np.vstack([np.hstack(pad[:3]), np.hstack(pad[3:])])
    ax.imshow(grid, cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylabel("PD (bottom)    HC (top)")
    ax.set_title(f"(a) UCI tablet spirals rendered for the model (T = {t})")


def panel_roc(ax, met):
    for j, (k, lab) in enumerate(LABELS.items()):
        a = met["analyses"][k]
        s = a["scores"]
        y = np.array([0 if is_hc(n) else 1 for n in s])
        fpr, tpr, _ = roc_curve(y, np.array(list(s.values())))
        ax.plot(fpr, tpr, color=f"C{j}", lw=2,
                label=f"{lab}: AUC {a['auc']:.3f} [{a['auc_ci'][0]:.2f}, {a['auc_ci'][1]:.2f}]")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("sensitivity")
    ax.set_title("(b) Frozen Zham spiral model on UCI (nothing refit)")
    ax.legend(fontsize=7, loc="lower right")


def panel_scores(ax, met):
    s = met["analyses"]["primary_static_hw"]["scores"]
    rng = np.random.default_rng(0)
    for j, (lab, grp) in enumerate((("HC", True), ("PD", False))):
        v = [p for n, p in s.items() if is_hc(n) == grp]
        ax.scatter(j + rng.uniform(-0.12, 0.12, len(v)), v, alpha=0.75, color=["C2", "C3"][j])
        ax.hlines(np.median(v), j - 0.25, j + 0.25, color="k")
    ax.axhline(0.5, ls="--", color="gray", lw=1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["healthy (15)", "Parkinson's (25)"])
    ax.set_ylabel("model probability of PD")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("(c) Person scores, primary; dashed = 0.5 threshold")


def panel_sens(ax, sens, met):
    rows = dict(sens["by_T"])
    p = met["analyses"]["primary_static_hw"]
    rows[str(met["thickness"])] = {"auc": p["auc"], "auc_ci": p["auc_ci"]}
    ts = sorted(rows, key=int)
    a = [rows[t]["auc"] for t in ts]
    ci = [rows[t]["auc_ci"] for t in ts]
    cols = ["C0" if int(t) == met["thickness"] else "C7" for t in ts]
    ax.bar(range(len(ts)), a, color=cols,
           yerr=[[x - c[0] for x, c in zip(a, ci)], [c[1] - x for x, c in zip(a, ci)]], capsize=3)
    ax.axhline(0.5, ls="--", color="k", lw=1)
    ax.set_xticks(range(len(ts)))
    ax.set_xticklabels([f"T={t}" + (" (pre-reg.)" if int(t) == met["thickness"] else "") for t in ts], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("person AUC, primary cohort")
    ax.set_title("(d) Line-thickness sensitivity (post-hoc, exploratory)")


def main():
    if os.path.exists(FIG):
        raise SystemExit(f"refusing to overwrite {FIG}")
    with open(R.METRICS, encoding="utf-8") as fh:
        met = json.load(fh)
    sens = sensitivity(met["thickness"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    panel_examples(axs[0, 0], met["thickness"])
    panel_roc(axs[0, 1], met)
    panel_scores(axs[1, 0], met)
    panel_sens(axs[1, 1], sens, met)
    fig.tight_layout()
    fig.savefig(FIG, dpi=300)
    print("wrote", FIG)


if __name__ == "__main__":
    main()
