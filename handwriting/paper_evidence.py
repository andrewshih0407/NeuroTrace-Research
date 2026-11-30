"""
Paper evidence package (after Round 8). Uses ONLY saved out-of-fold person probabilities; nothing is refit and
no threshold is tuned here (every decision uses the pre-stated 0.5 rule of its round).

Headline models (fixed by the round rules, not by this script):
  Handwriting: Round 7 H7.3 nested selected model on strokes-only images (HandPD meander, HandPD spiral,
               Zham spiral, Zham wave), Round 7 HandPD meander+spiral fusion, Round 8 H8.1 Zham fusion.
  Voice:       Round 8 PRIMARY (recording-mean wav2vec2 layer-6 + LR) for KCL ReadText, KCL dialogue,
               Figshare /a/ (ahh), Figshare vowels; Round 8 ReadText + dialogue fusion.
Outputs (results_cv/paper/, never overwritten): fig_p1_roc.png, fig_p2_calibration.png, fig_p3_decision_curve.png,
fig_p4_master_table.png, paper_person_probs.json, paper_evidence_summary.txt.
"""
import json
import os
from datetime import date

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from improve_cv import subject_collapse  # noqa: E402
from r8h_run import fusion_block, r7_reps  # noqa: E402
from round5 import load_cohort, subject_level  # noqa: E402

OUT = os.path.join("results_cv", "paper")
os.makedirs(OUT, exist_ok=True)
VOICE_CK = os.path.join(os.environ.get("DATA_ROOT", "."), "neurotrace", 'voice_audit', 'checkpoints', 'round8')
N_BOOT = 2000
RNG = np.random.default_rng(42)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
TAB = plt.get_cmap("tab10").colors


# ------------------------------------------------------------------ person probabilities ---
def hw_single(cohort):
    sy, sp = subject_level(load_cohort(cohort), list(r7_reps(cohort)["selected"]))
    return np.asarray(sy, int), np.asarray(sp, float)


def hw_fusion(a, b):
    sy, sp = fusion_block(a, b, "selected")
    return np.asarray(sy, int), np.asarray(sp, float)


def voice_task(task):
    with open(os.path.join(VOICE_CK, f"v8_{task}.json"), encoding="utf-8") as fh:
        r = json.load(fh)
    pos = r["classes"][1]
    p = np.mean(np.asarray(r["reps"]["PRIMARY_w2v_mid_lr"]), axis=0)[:, 1]
    y = np.array([int(lab == pos) for lab in r["person_labels"]])
    return r, y, p


def voice_fusion():
    rt, _yt, pt = voice_task("text_pd_vs_hc")
    rd, _yd, pd = voice_task("dialogue_pd_vs_hc")
    a = dict(zip(rt["persons"], zip(rt["person_labels"], pt)))
    b = dict(zip(rd["persons"], zip(rd["person_labels"], pd)))
    both = sorted(set(a) & set(b))
    lo = lambda q: np.log(np.clip(q, 1e-7, 1 - 1e-7) / (1 - np.clip(q, 1e-7, 1 - 1e-7)))  # noqa: E731
    z = np.array([(lo(a[s][1]) + lo(b[s][1])) / 2 for s in both])
    y = np.array([int(a[s][0] == rt["classes"][1]) for s in both])
    return y, 1 / (1 + np.exp(-z))


def models():
    m = {"HW HandPD meander (R7)": hw_single("meander"),
         "HW HandPD spiral (R7)": hw_single("handpd_spiral"),
         "HW HandPD meander+spiral (R7)": hw_fusion("meander", "handpd_spiral"),
         "HW Zham spiral (R7)": hw_single("spiral"),
         "HW Zham wave (R7)": hw_single("wave"),
         "HW Zham spiral+wave (R8)": hw_fusion("spiral", "wave")}
    for task, name in (("text_pd_vs_hc", "Voice KCL reading (R8)"), ("dialogue_pd_vs_hc", "Voice KCL dialogue (R8)"),
                       ("ahh_pd_vs_hc", "Voice sustained /a/ (R8)"), ("vowels_pd_vs_hc", "Voice vowels (R8)")):
        _r, y, p = voice_task(task)
        m[name] = (y, p)
    m["Voice KCL reading+dialogue (R8)"] = voice_fusion()
    return m


# ------------------------------------------------------------------ statistics ---
def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def boot_ci(y, p, fn):
    vals = []
    n = len(y)
    for _ in range(N_BOOT):
        i = RNG.integers(0, n, n)
        if len(set(y[i])) < 2:
            continue
        vals.append(fn(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def cp(k, n):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return float(lo), float(hi)


def summary_row(y, p):
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    n = len(y)
    brier = float(np.mean((p - y) ** 2))
    return {"n": n, "n_pd": int(y.sum()), "n_hc": int(n - y.sum()),
            "accuracy": (tp + tn) / n, "accuracy_ci": cp(tp + tn, n),
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2,
            "ppv": tp / (tp + fp) if tp + fp else float("nan"), "npv": tn / (tn + fn) if tn + fn else float("nan"),
            "auc": auc(y, p), "auc_ci": boot_ci(y, p, auc), "brier": brier,
            "brier_reference_prevalence": float(np.mean((y.mean() - y) ** 2)),
            "majority_floor": max(y.mean(), 1 - y.mean()), "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn}}


# ------------------------------------------------------------------ figures ---
def roc_points(y, p):
    from sklearn.metrics import roc_curve
    f, t, _ = roc_curve(y, p)
    return f, t


def fig_roc(ms, rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, prefix, title in ((axes[0], "HW", "Handwriting (person level)"), (axes[1], "Voice", "Voice (person level)")):
        names = [k for k in ms if k.startswith(prefix)]
        for i, k in enumerate(names):
            y, p = ms[k]
            f, t = roc_points(y, p)
            ax.plot(f, t, color=TAB[i], lw=1.6, label=f"{k.split(' ', 1)[1]}  AUC {rows[k]['auc']:.2f}")
        ax.plot([0, 1], [0, 1], ":", color="grey", lw=1)
        ax.set(xlabel="1 - specificity", ylabel="sensitivity", title=title, xlim=(0, 1), ylim=(0, 1.01))
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("Out-of-fold ROC curves (person-split cross-validation; AUC 95% CIs in the master table)")
    fig.tight_layout()
    return fig


def fig_calibration(ms, rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    bins = np.linspace(0, 1, 6)
    for ax, prefix, title in ((axes[0], "HW", "Handwriting"), (axes[1], "Voice", "Voice")):
        names = [k for k in ms if k.startswith(prefix)]
        for i, k in enumerate(names):
            y, p = ms[k]
            idx = np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2)
            xs, ys = [], []
            for b in range(len(bins) - 1):
                if (idx == b).sum() >= 3:
                    xs.append(p[idx == b].mean()); ys.append(y[idx == b].mean())
            ax.plot(xs, ys, "o-", color=TAB[i], lw=1.3, ms=4,
                    label=f"{k.split(' ', 1)[1]}  Brier {rows[k]['brier']:.3f}")
        ax.plot([0, 1], [0, 1], ":", color="grey", lw=1)
        ax.set(xlabel="mean predicted probability of PD (5 bins, >= 3 persons)", ylabel="observed fraction with PD",
               title=f"{title}: calibration", xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    return fig


def net_benefit(y, p, t):
    n = len(y)
    pred = p >= t
    tp = ((pred == 1) & (y == 1)).sum(); fp = ((pred == 1) & (y == 0)).sum()
    return tp / n - fp / n * t / (1 - t)


def fig_dca(ms):
    ts = np.linspace(0.05, 0.8, 76)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, prefix, title in ((axes[0], "HW", "Handwriting"), (axes[1], "Voice", "Voice")):
        names = [k for k in ms if k.startswith(prefix)]
        for i, k in enumerate(names):
            y, p = ms[k]
            ax.plot(ts, [net_benefit(y, p, t) for t in ts], color=TAB[i], lw=1.4, label=k.split(" ", 1)[1])
        ax.axhline(0, color="black", lw=0.8, label="treat none")
        ax.set(xlabel="threshold probability", ylabel="net benefit", title=f"{title}: decision curves", xlim=(0.05, 0.8))
        ax.set_ylim(-0.1, 0.85)
        ax.legend(fontsize=7, loc="upper right")
    fig.text(0.5, 0.005, "'Treat all' differs per cohort (prevalence) and is omitted for legibility; it is "
             "listed per model in paper_evidence_summary.txt.", ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def fig_table(rows):
    cols = ["n (PD/HC)", "AUC [95% CI]", "Accuracy [95% CI]", "Sens", "Spec", "Brier", "Floor", "Meets 0.83/0.83"]
    cells = []
    for k, r in rows.items():
        ok = r["auc"] >= 0.83 and r["accuracy"] >= 0.83
        cells.append([f"{r['n']} ({r['n_pd']}/{r['n_hc']})", f"{r['auc']:.3f} [{r['auc_ci'][0]:.2f}, {r['auc_ci'][1]:.2f}]",
                      f"{r['accuracy']:.3f} [{r['accuracy_ci'][0]:.2f}, {r['accuracy_ci'][1]:.2f}]",
                      f"{r['sensitivity']:.2f}", f"{r['specificity']:.2f}", f"{r['brier']:.3f}",
                      f"{r['majority_floor']:.2f}", "yes" if ok else "no"])
    fig, ax = plt.subplots(figsize=(12, 0.42 * len(rows) + 1.2))
    ax.axis("off")
    t = ax.table(cellText=cells, rowLabels=list(rows), colLabels=cols, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(7.5)
    t.scale(1, 1.35)
    for (i, j), c in t.get_celld().items():
        if i > 0 and j == len(cols) - 1:
            c.set_facecolor("#d9ead3" if cells[i - 1][-1] == "yes" else "#f4cccc")
    ax.set_title("Master results table: person-level, out-of-fold, threshold 0.5 (no tuning on test data)", fontsize=9)
    fig.tight_layout()
    return fig


def save_fig(fig, name):
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        raise SystemExit(f"refusing to overwrite {p}")
    fig.savefig(p, dpi=600)
    plt.close(fig)


def main():
    ms = models()
    rows = {k: summary_row(*v) for k, v in ms.items()}
    save_fig(fig_roc(ms, rows), "fig_p1_roc.png")
    save_fig(fig_calibration(ms, rows), "fig_p2_calibration.png")
    save_fig(fig_dca(ms), "fig_p3_decision_curve.png")
    save_fig(fig_table(rows), "fig_p4_master_table.png")
    L = ["NeuroTrace paper evidence: master table (person level, out-of-fold, threshold 0.5)", "=" * 70,
         f"Built {date.today().isoformat()} from saved Round 7 / Round 8 out-of-fold probabilities; nothing refit.", ""]
    for k, r in rows.items():
        prev = r["n_pd"] / r["n"]
        L.append(f"{k}: n {r['n']} ({r['n_pd']} PD / {r['n_hc']} HC); AUC {r['auc']:.3f} [{r['auc_ci'][0]:.3f}, "
                 f"{r['auc_ci'][1]:.3f}]; acc {r['accuracy']:.3f} [{r['accuracy_ci'][0]:.3f}, {r['accuracy_ci'][1]:.3f}]; "
                 f"sens {r['sensitivity']:.3f}; spec {r['specificity']:.3f}; bal acc {r['balanced_accuracy']:.3f}; "
                 f"PPV {r['ppv']:.3f}; NPV {r['npv']:.3f}; Brier {r['brier']:.3f} (prevalence-only "
                 f"{r['brier_reference_prevalence']:.3f}); floor {r['majority_floor']:.3f}; "
                 f"treat-all net benefit at t=0.5 {prev - (1 - prev):.3f}; "
                 f"meets 0.83/0.83: {r['auc'] >= 0.83 and r['accuracy'] >= 0.83}")
    for name, text in (("paper_evidence_summary.txt", "\n".join(L) + "\n"),):
        p = os.path.join(OUT, name)
        if os.path.exists(p):
            raise SystemExit(f"refusing to overwrite {p}")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(text)
    with open(os.path.join(OUT, "paper_person_probs.json"), "w", encoding="utf-8") as fh:
        json.dump({k: {"y": v[0].tolist(), "p": v[1].tolist(), "summary": rows[k]} for k, v in ms.items()}, fh, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
