"""H5 figures (600 dpi, matplotlib defaults, DejaVu Sans, tab10, titles above axes)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from r6_common import BG_CONFIRMED, BG_NONE, COHORTS, FIG_DIR, IMAGE_COHORTS, PARTIAL, load  # noqa: E402

plt.rcParams["font.family"] = "DejaVu Sans"
DPI = 600
TAB = plt.get_cmap("tab10").colors
LABEL = {"meander": "HandPD\nmeander", "handpd_spiral": "HandPD\nspiral", "fusion": "HandPD\nfusion",
         "spiral": "Zham\nspiral", "wave": "Zham\nwave"}


def _bars(ax, series, title, refs=()):
    w = 0.8 / len(series)
    for k, (lab, blocks) in enumerate(series):
        x = np.arange(len(COHORTS)) + (k - (len(series) - 1) / 2) * w
        v = np.array([b["auc"] for b in blocks])
        err = np.array([[b["auc"] - b["auc_ci"][0], b["auc_ci"][1] - b["auc"]] for b in blocks]).T
        ax.bar(x, v, w, yerr=err, capsize=3, color=TAB[k], label=lab)
    for y, style, lab in refs:
        ax.axhline(y, color="grey", linestyle=style, linewidth=1, label=lab)
    ax.set_xticks(np.arange(len(COHORTS)), [LABEL[c] for c in COHORTS], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Subject-level AUC (95% CI)")
    ax.set_title(title)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False)


def fig_background():
    h2 = {c: load(f"h2_{c}") for c in COHORTS}
    h3 = {c: load(f"h3_{c}") for c in COHORTS}
    fig = plt.figure(figsize=(10, 7.5))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.5])
    for j, c in enumerate(IMAGE_COHORTS):
        for i, kind in enumerate(("original", "background_only")):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(Image.open(h2[c]["example_paths"][kind][1]).convert("RGB").resize((224, 224)))
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{LABEL[c].replace(chr(10), ' ')}: {'original' if i == 0 else 'background only'}", fontsize=7)
    ax = fig.add_subplot(gs[2, :])
    _bars(ax, [("Original image", [h3[c]["original"] for c in COHORTS]),
               ("Background only", [h2[c]["background_only"] for c in COHORTS])],
          "Model A on background-only inputs (PD examples above)",
          refs=[(BG_CONFIRMED, "--", "0.75 confound rule"), (BG_NONE, ":", "0.65 rule")])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_r6_background.png"), dpi=DPI)
    plt.close(fig)


def fig_strokes():
    h3 = {c: load(f"h3_{c}") for c in COHORTS}
    fig, ax = plt.subplots(figsize=(8, 4.3))
    _bars(ax, [("Original image", [h3[c]["original"] for c in COHORTS]),
               ("Strokes only", [h3[c]["strokes_only"] for c in COHORTS])],
          "Original vs strokes-only input (model A, grouped CV)", refs=[(0.5, ":", "chance")])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_r6_strokes_only_results.png"), dpi=DPI)
    plt.close(fig)


def fig_cam():
    rows = []
    for c in ("meander", "spiral", "wave"):
        kept = dict(np.load(os.path.join(PARTIAL, f"h4_{c}_maps.npz"), allow_pickle=True)["kept"].item())
        for y in (0, 1):
            k = next((i for i, v in kept.items() if v["y"] == y), None)
            if k is not None:
                rows.append((c, y, kept[k]))
    fig, axes = plt.subplots(len(rows), 3, figsize=(6.6, 2.2 * len(rows)))
    for r, (c, y, v) in enumerate(rows):
        name = f"{LABEL[c].replace(chr(10), ' ')}, {'PD' if y else 'HC'}"
        orig = Image.open(v["original_path"]).convert("RGB").resize((224, 224))
        panels = [(orig, None, "original"), (v["strokes"], None, "strokes only"),
                  (v["strokes"], v["c_gradcam_28x28"], "Grad-CAM 28x28")]
        for j, (img, cam, t) in enumerate(panels):
            ax = axes[r, j]
            ax.imshow(img)
            if cam is not None:
                ax.imshow(cam, cmap="jet", alpha=0.5)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{name}: {t}", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_r6_cam_strokes_only.png"), dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    fig_background()
    fig_strokes()
    fig_cam()
    print("figures written")
