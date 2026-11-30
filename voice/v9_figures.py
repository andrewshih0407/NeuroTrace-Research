"""V9 figures (600 dpi, matplotlib defaults, DejaVu Sans, tab10, titles above axes)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import RESULTS, TASKS, load_ckpt  # noqa: E402

plt.rcParams["font.family"] = "DejaVu Sans"
DPI = 600
TAB10 = plt.get_cmap("tab10").colors
SHORT = {"fourclass_vowels": "Four-class vowels\n(macro OvR AUC)", "ahh_pd_vs_hc": "AHH\nPD vs HC",
         "vowels_pd_vs_hc": "Vowels\nPD vs HC", "text_pd_vs_hc": "Text (KCL)\nPD vs HC"}


def _err(v, ci):
    return [[v - ci[0]], [ci[1] - v]]


def bars(ax, series: list[tuple[str, list[float], list[list[float]]]], title: str, ylabel: str, ref=None):
    tasks = list(TASKS)
    w = 0.8 / len(series)
    for k, (lab, vals, cis) in enumerate(series):
        x = np.arange(len(tasks)) + (k - (len(series) - 1) / 2) * w
        err = np.array([[v - c[0], c[1] - v] for v, c in zip(vals, cis)]).T
        ax.bar(x, vals, w, yerr=err, capsize=3, color=TAB10[k], label=lab)
    for r, style in (ref or []):
        ax.axhline(r, color="grey", linestyle=style, linewidth=1)
    labels = [SHORT[t] if "AUC" in ylabel else SHORT[t].replace("(macro OvR AUC)", "(accuracy)") for t in tasks]
    ax.set_xticks(np.arange(len(tasks)), labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=len(series), frameon=False)


def fig_leaky(v56: dict, v78: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    g = {t: v56["tasks"][t]["runs"]["svm"]["evaluation"] for t in TASKS}
    lk = {t: v78["leaky"][t]["recording_level"] for t in TASKS}
    for ax, key, cikey, ylabel in ((axes[0], "accuracy", "accuracy_ci_clopper_pearson", "Accuracy (95% CI)"),
                                   (axes[1], "auc", "auc_ci", "AUC (95% CI)")):
        series = [("LEAKY record-level split (recordings)", [lk[t][key] for t in TASKS], [lk[t][cikey] for t in TASKS]),
                  ("Grouped CV, recordings", [g[t]["recording_level"][key] for t in TASKS],
                   [g[t]["recording_level"][cikey] for t in TASKS]),
                  ("Grouped CV, persons", [g[t]["subject_level"][key] for t in TASKS],
                   [g[t]["subject_level"][cikey] for t in TASKS])]
        bars(ax, series, f"{'Accuracy' if key == 'accuracy' else 'AUC'}: LEAKY vs person-grouped", ylabel,
             ref=[(0.5, ":")] if key == "auc" else None)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_r6_voice_leaky_vs_grouped.png", dpi=DPI)
    plt.close(fig)


def fig_cm(v56: dict) -> None:
    ev = v56["tasks"]["fourclass_vowels"]["runs"]["svm"]["evaluation"]["subject_level"]
    cm = np.array(ev["confusion_rows_true_cols_pred"])
    cls = ev["class_order"]
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cm)
    for i in range(len(cls)):
        for j in range(len(cls)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] < cm.max() / 2 else "black")
    ax.set_xticks(range(len(cls)), cls)
    ax.set_yticks(range(len(cls)), cls)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Four-class vowels, persons (n={cm.sum()})\ngrouped CV, balanced acc "
                 f"{ev['balanced_accuracy']:.2f}, macro AUC {ev['auc']:.2f}", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_r6_voice_fourclass_cm.png", dpi=DPI)
    plt.close(fig)


def fig_confounds(v56: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    runs = [("Primary SVM, 33 features", "svm"), ("Conditions only (6 features)", "conditions_only_svm"),
            ("Ablation: no duration/RMS (30 features)", "ablation_no_duration_rms_svm")]
    series = []
    for lab, run in runs:
        ev = [v56["tasks"][t]["runs"][run]["evaluation"]["subject_level"] for t in TASKS]
        series.append((lab, [e["auc"] for e in ev], [e["auc_ci"] for e in ev]))
    bars(ax, series, "Recording-condition confound tests (person-level AUC)", "AUC (95% CI)",
         ref=[(0.75, "--"), (0.5, ":")])
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_r6_voice_confounds.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    v56, v78 = load_ckpt("v5_v6_summary"), load_ckpt("v7_v8_summary")
    fig_leaky(v56, v78)
    fig_cm(v56)
    fig_confounds(v56)
    print("figures written")
