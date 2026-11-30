"""Round-5 figures: 600 dpi, matplotlib defaults, DejaVu Sans, tab10, titles above axes."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import evaluate_cv  # noqa: E402
from improve_cv import OUT_DIR  # noqa: E402
from round5_report import ARMS, COHORTS, METHODS, NICE  # noqa: E402

FIG_DIR = os.path.join(OUT_DIR, "figures")
DPI = 600
TAB = plt.get_cmap("tab10").colors
IMAGE_COHORTS = ("meander", "handpd_spiral", "spiral", "wave")
plt.rcParams["font.family"] = "DejaVu Sans"


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    p = os.path.join(FIG_DIR, f"{name}.png")
    assert not os.path.exists(p), f"{p} exists; refusing to overwrite"
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return p


def _first_of_class(c, label):
    return next(i for i in range(len(c["y"])) if c["y"][i] == label)


def fig_variants(cohorts):
    rows = [(k, lab) for k in IMAGE_COHORTS for lab in (0, 1)]
    fig, axes = plt.subplots(len(rows), 4, figsize=(8, 2 * len(rows)))
    for r, (k, lab) in enumerate(rows):
        c = cohorts[k]
        i = _first_of_class(c, lab)
        srcs = [c["paths"][i]] + [c["variants"][a][i] for a in ARMS[1:]]
        imgs = evaluate_cv._load_batch(srcs).astype(np.uint8)
        for col, (a, im) in enumerate(zip(ARMS, imgs)):
            ax = axes[r, col]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{NICE[k]}, {'HC' if lab == 0 else 'PD'}\n{a}", fontsize=8)
    fig.tight_layout()
    return _save(fig, "fig_r5_variants")


def fig_necessity(a1):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(COHORTS))
    width = 0.2
    for j, arm in enumerate(ARMS):
        auc = np.array([a1[c][arm]["auc"] for c in COHORTS])
        lo = np.array([a1[c][arm]["auc_ci"][0] for c in COHORTS])
        hi = np.array([a1[c][arm]["auc_ci"][1] for c in COHORTS])
        ax.errorbar(x + (j - 1.5) * width, auc, yerr=[auc - lo, hi - auc], fmt="o",
                    color=TAB[j], capsize=3, label=arm)
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=1, label="chance")
    ax.set_xticks(x)
    ax.set_xticklabels([NICE[c] for c in COHORTS], rotation=15)
    ax.set_ylabel("Subject-level AUC (95% CI)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Model A on original and edited drawings")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    return _save(fig, "fig_r5_necessity")


def fig_highres(picks, kept, cohorts):
    cols = ("b_gradcam_14x14", "c_gradcam_28x28", "d_ig")
    fig, axes = plt.subplots(len(picks), 4, figsize=(8, 2.1 * len(picks)))
    for r, e in enumerate(picks):
        c = cohorts[e["task"]]
        i = next(q for q, p in enumerate(c["paths"]) if os.path.basename(p) == e["file"])
        k = kept[e["task"]][i]
        ax = axes[r, 0]
        ax.imshow(k["img"]); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{NICE[e['task']]}, {e['truth']}\n{e['file']}", fontsize=7)
        for col, m in enumerate(cols, start=1):
            ax = axes[r, col]
            ax.imshow(k["img"])
            ax.imshow(k[m], cmap="inferno", alpha=0.55, vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(METHODS[m].split(",")[0], fontsize=7)
    fig.tight_layout()
    return _save(fig, "fig_r5_highres_cam")


def fig_localization(attr):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(IMAGE_COHORTS))
    width = 0.2
    for j, m in enumerate(METHODS):
        d = np.array([attr[c]["localisation"][m]["mean_diff"] for c in IMAGE_COHORTS])
        lo = np.array([attr[c]["localisation"][m]["ci"][0] for c in IMAGE_COHORTS])
        hi = np.array([attr[c]["localisation"][m]["ci"][1] for c in IMAGE_COHORTS])
        ax.errorbar(x + (j - 1.5) * width, d, yerr=[d - lo, hi - d], fmt="o",
                    color=TAB[j], capsize=3, label=METHODS[m].split(",")[0])
    ax.axhline(0, color="grey", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([NICE[c] for c in IMAGE_COHORTS])
    ax.set_ylabel("On-ink share minus ink coverage\n(participant-bootstrap 95% CI)")
    ax.set_title("Attribution localisation on the patient's strokes")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, "fig_r5_localization")


def make_all(res, cohorts, kept):
    out = [fig_variants(cohorts), fig_necessity(res["analysis1"]),
           fig_highres(res["example_picks"], kept, cohorts),
           fig_localization(res["attribution"])]
    for p in out:
        print(f"  figure -> {p}", flush=True)
    return out
