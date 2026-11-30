"""
Paper evidence figures, part 2 (after Round 8). Built from saved results; no model is refit except the
held-out EfficientNetV2-B0 heads that Grad-CAM needs (round-5 machinery, repeat-0 folds: each image is explained
by a head that never saw that person).
  fig_p5_permutation_null.png   null AUC histograms of the label-permutation tests vs the observed AUC
  fig_p6_roc_bands.png          one ROC panel per headline model with a 95% person-bootstrap band
  fig_p7_confusion.png          person-level confusion matrices at threshold 0.5
  fig_p8_gradcam_<cohort>.png   Grad-CAM (14x14, block5e_add) on strokes-only inputs, 4 cohorts
Example choice for Grad-CAM is fixed by rule, not by eye: per cohort the 2 PD and 2 healthy images with the most
confident CORRECT held-out prediction, plus the 2 most confident WRONG predictions (if any).
Outputs go to results_cv/paper/ and are never overwritten.
"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join("results_cv", "paper")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
TAB = plt.get_cmap("tab10").colors
RNG = np.random.default_rng(7)


def save_fig(fig, name):
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        print(f"exists, skipped: {p}")
        plt.close(fig)
        return
    fig.savefig(p, dpi=600)
    plt.close(fig)
    print(f"wrote {p}")


def load_probs():
    with open(os.path.join(OUT, "paper_person_probs.json"), encoding="utf-8") as fh:
        d = json.load(fh)
    return {k: (np.asarray(v["y"]), np.asarray(v["p"]), v["summary"]) for k, v in d.items()}


# ------------------------------------------------------------------ p5 permutation ---
def fig_permutation():
    names = {"kcl_reading": "Voice: KCL reading", "kcl_reading_dialogue": "Voice: KCL reading + dialogue",
             "zham_fusion": "Handwriting: Zham spiral + wave", "handpd_meander": "Handwriting: HandPD meander"}
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2))
    for ax, (k, title) in zip(axes.ravel(), names.items()):
        with open(os.path.join(OUT, f"permutation_{k}.json"), encoding="utf-8") as fh:
            r = json.load(fh)
        ax.hist(r["null"], bins=np.linspace(0, 1, 41), color=TAB[7], edgecolor="white",
                label=f"shuffled labels (n = {r['n_perm']})")
        ax.axvline(r["observed_auc"], color=TAB[3], lw=2, label=f"real labels: AUC {r['observed_auc']:.3f}")
        ax.axvline(0.5, color="black", ls=":", lw=1)
        ax.set(title=title, xlabel="AUC of the whole pipeline", ylabel="count", xlim=(0, 1))
        ax.text(0.02, 0.95, f"p = {r['p_value']:.3f}\nnull mean {r['null_mean']:.2f}", transform=ax.transAxes,
                va="top", fontsize=8)
        ax.legend(fontsize=7, loc="upper center")
    fig.suptitle("Label-permutation tests: the full pipeline retrained on shuffled diagnoses scores at chance;\n"
                 "the real models are far outside that distribution", fontsize=10)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ p6 ROC bands ---
def roc_band(y, p, n_boot=2000):
    from sklearn.metrics import roc_curve
    grid = np.linspace(0, 1, 101)
    curves = []
    for _ in range(n_boot):
        i = RNG.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        f, t, _ = roc_curve(y[i], p[i])
        curves.append(np.interp(grid, f, t))
    f, t, _ = roc_curve(y, p)
    return grid, np.percentile(curves, 2.5, axis=0), np.percentile(curves, 97.5, axis=0), f, t


def fig_roc_bands(m):
    keys = list(m)
    fig, axes = plt.subplots(3, 4, figsize=(12, 9.2))
    for ax, k in zip(axes.ravel(), keys):
        y, p, s = m[k]
        grid, lo, hi, f, t = roc_band(y, p)
        c = TAB[0] if k.startswith("HW") else TAB[1]
        ax.fill_between(grid, lo, hi, color=c, alpha=0.2, lw=0)
        ax.plot(f, t, color=c, lw=1.8)
        ax.plot([0, 1], [0, 1], ":", color="grey", lw=1)
        ax.plot(1 - s["specificity"], s["sensitivity"], "o", color="black", ms=4)
        ax.set(xlim=(0, 1), ylim=(0, 1.01))
        ax.set_title(k.replace("HW ", "Handwriting: ").replace("Voice ", "Voice: "), fontsize=8)
        ax.text(0.97, 0.05, f"AUC {s['auc']:.3f}\n[{s['auc_ci'][0]:.2f}, {s['auc_ci'][1]:.2f}]\nn = {s['n']}",
                ha="right", va="bottom", transform=ax.transAxes, fontsize=7.5)
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("1 - specificity")
    for ax in axes[:, 0]:
        ax.set_ylabel("sensitivity")
    fig.suptitle("Person-level out-of-fold ROC curves with 95% person-bootstrap bands "
                 "(dot = operating point at threshold 0.5)", fontsize=10)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ p7 confusion ---
def fig_confusion(m):
    keys = list(m)
    fig, axes = plt.subplots(3, 4, figsize=(11, 8.6))
    for ax, k in zip(axes.ravel(), keys):
        _y, _p, s = m[k]
        c = s["confusion"]
        M = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        ax.imshow(M / M.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                frac = M[i, j] / M[i].sum()
                ax.text(j, i, f"{M[i, j]}\n({frac:.0%})", ha="center", va="center", fontsize=8,
                        color="white" if frac > 0.6 else "black")
        ax.set_xticks([0, 1], ["healthy", "PD"])
        ax.set_yticks([0, 1], ["healthy", "PD"])
        ax.set_title(f"{k}\nacc {s['accuracy']:.3f}, bal acc {s['balanced_accuracy']:.3f}", fontsize=7.5)
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("predicted")
    for ax in axes[:, 0]:
        ax.set_ylabel("true")
    fig.suptitle("Person-level confusion matrices (threshold 0.5; row-normalised colour)", fontsize=10)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ p8 Grad-CAM ---
COHORT_TITLE = {"meander": "HandPD meander", "handpd_spiral": "HandPD spiral", "spiral": "Zham spiral",
                "wave": "Zham wave"}


def gradcam_cohort(cohort):
    from PIL import Image

    import evaluate_cv
    import r5_attribution as ra
    from r5_variants import patient_ink
    from r8h_run import strokes_paths
    from round5 import load_cohort

    c = load_cohort(cohort)
    paths = strokes_paths(cohort)
    X = evaluate_cv.embeddings(f"r5_{cohort}_strokes_only", paths)
    heads, fold_of = ra.heldout_heads(X, c["y"], c["g"])
    lin = [ra.linear_head(h) for h in heads]
    p = np.array([heads[fold_of[i]].predict_proba(X[i:i + 1])[0, 1] for i in range(len(paths))])
    y = np.asarray(c["y"])
    correct = (p >= 0.5) == (y == 1)
    conf = np.abs(p - 0.5)
    pick = []
    for cls in (1, 0):
        idx = np.flatnonzero(correct & (y == cls))
        pick += [(int(i), "correct") for i in idx[np.argsort(-conf[idx])][:2]]
    wrong = np.flatnonzero(~correct)
    pick += [(int(i), "wrong") for i in wrong[np.argsort(-conf[wrong])][:2]]
    rows = []
    for i, kind in pick:
        x = evaluate_cv._load_batch([paths[i]])[0]
        w, b = lin[fold_of[i]]
        pred_sign = 1.0 if p[i] >= 0.5 else -1.0          # explain the PREDICTED class
        maps, logit = ra.gradcam_maps(x, w, b, pred_sign)
        assert abs(1 / (1 + np.exp(-logit)) - p[i]) < 1e-3, "Grad-CAM logit does not match the head"
        mask = patient_ink(np.clip(x, 0, 255).astype(np.uint8), "spiral")
        orig = np.asarray(Image.open(c["paths"][i]).convert("RGB").resize((224, 224)))
        rows.append({"orig": orig, "strokes": np.clip(x, 0, 255).astype(np.uint8), "cam": maps["b_gradcam_14x14"],
                     "y": int(y[i]), "p": float(p[i]), "kind": kind,
                     "on_ink": float(ra.on_ink(maps["b_gradcam_14x14"], mask))})
    fig, axes = plt.subplots(3, len(rows), figsize=(2.1 * len(rows), 6.8))
    axes = np.asarray(axes).reshape(3, len(rows))
    for j, r in enumerate(rows):
        truth = "PD" if r["y"] == 1 else "healthy"
        pred = "PD" if r["p"] >= 0.5 else "healthy"
        col = TAB[2] if r["kind"] == "correct" else TAB[3]
        axes[0, j].imshow(r["orig"])
        axes[0, j].set_title(f"true {truth}\npred {pred} (p_PD {r['p']:.2f})", fontsize=7.5, color=col)
        axes[1, j].imshow(r["strokes"])
        axes[2, j].imshow(r["strokes"])
        axes[2, j].imshow(r["cam"], cmap="jet", alpha=0.45, extent=(0, 224, 224, 0), interpolation="bilinear")
        axes[2, j].set_xlabel(f"on-ink share {r['on_ink']:.2f}", fontsize=7)
        for a in axes[:, j]:
            a.set_xticks([])
            a.set_yticks([])
    axes[0, 0].set_ylabel("original scan", fontsize=8)
    axes[1, 0].set_ylabel("strokes-only input", fontsize=8)
    axes[2, 0].set_ylabel("Grad-CAM (predicted class)", fontsize=8)
    fig.suptitle(f"{COHORT_TITLE[cohort]}: Grad-CAM of the EfficientNetV2-B0 member, held-out heads "
                 "(green = correct, red = error)", fontsize=9)
    fig.tight_layout()
    return fig


def main():
    m = load_probs()
    save_fig(fig_permutation(), "fig_p5_permutation_null.png")
    save_fig(fig_roc_bands(m), "fig_p6_roc_bands.png")
    save_fig(fig_confusion(m), "fig_p7_confusion.png")
    for cohort in COHORT_TITLE:
        name = f"fig_p8_gradcam_{cohort}.png"
        if os.path.exists(os.path.join(OUT, name)):
            print(f"exists, skipped: {name}")
            continue
        save_fig(gradcam_cohort(cohort), name)


if __name__ == "__main__":
    main()
