"""
NeuroTrace Round 10 evidence report: multiple-testing correction and one combined evidence figure. Rules written
2026-11-30 BEFORE any 1000-permutation p-value existed (the permutation jobs were still running).

MULTIPLE-TESTING FAMILY (fixed now): the four headline claims of the paper, each tested by its 1000-permutation
test: HandPD meander, Zham spiral+wave fusion, KCL reading, KCL reading+dialogue fusion. Holm-Bonferroni at
alpha 0.05 over these four. Also reported, because Rounds 1-9 tried many models on the same people: for each test,
the largest number of tests k for which plain Bonferroni would still pass (k_max = floor(0.05 / p)). With 1000
permutations the smallest possible p is 1/1001, so k_max <= 50. Readers can compare k_max with the number of
models tried.

FIGURE fig_p9_round10_evidence.png (4 panels): (a) 1000-permutation nulls with the observed AUC; (b) learning
curves (mean +/- SD of person AUC vs fraction of training persons); (c) Round 10 Part A: Round 6 vs normalized
(N2) vs N2 conditions-only person AUC per task; (d) voice transfer to Italian: frozen Round 8 model on speech /
silence-only / speech-only (Round 9/9b) and the Round 10b robust model on speech / silence-only.
Outputs results_cv/paper/round10_evidence_summary.txt and fig_p9_round10_evidence.png (never overwritten).
USAGE  python paper_round10_report.py
"""
import json
import math
import os

import numpy as np

PAPER = os.path.join("results_cv", "paper")
VR = os.path.join(os.environ.get("DATA_ROOT", "."), "neurotrace", 'voice_audit', 'results')
SUMMARY = os.path.join(PAPER, "round10_evidence_summary.txt")
FIG = os.path.join(PAPER, "fig_p9_round10_evidence.png")
FAMILY = [("handpd_meander", "HandPD meander"), ("zham_fusion", "Zham spiral + wave"),
          ("kcl_reading", "KCL reading"), ("kcl_reading_dialogue", "KCL reading + dialogue")]


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def holm(ps, alpha=0.05):
    order = np.argsort(ps)
    adj, running = np.zeros(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj, adj <= alpha


def panel_perm(ax, perms):
    for j, (key, lab) in enumerate(FAMILY):
        r = perms[key]
        ax.hist(r["null"], bins=30, alpha=0.45, label=f"{lab} (obs {r['observed_auc']:.3f})", color=f"C{j}")
        ax.axvline(r["observed_auc"], color=f"C{j}", lw=2)
    ax.set_xlabel("AUC with shuffled labels (1000 permutations)")
    ax.set_ylabel("count")
    ax.set_title("(a) Permutation nulls; lines = real AUC")
    ax.legend(fontsize=6)


def panel_lc(ax, lcs):
    for j, (name, rows) in enumerate(lcs.items()):
        fr = sorted(rows, key=float)
        ax.errorbar([float(f) for f in fr], [rows[f]["mean"] for f in fr], yerr=[rows[f]["sd"] for f in fr],
                    marker="o", capsize=3, label=name, color=f"C{j}")
    ax.axhline(0.5, ls="--", color="k", lw=1)
    ax.set_xlabel("fraction of training persons kept")
    ax.set_ylabel("person AUC")
    ax.set_ylim(0.3, 1.02)
    ax.set_title("(b) Learning curves")
    ax.legend(fontsize=7)


def panel_norm(ax, norm):
    tasks = ["fourclass_vowels", "vowels_pd_vs_hc", "ahh_pd_vs_hc", "text_pd_vs_hc"]
    arms = [("round6_svm_same_persons", "Round 6"), ("N2_svm", "normalized (N2)"),
            ("N2_conditions_only_svm", "N2 conditions-only")]
    for j, (k, lab) in enumerate(arms):
        a = [norm["tasks"][t][k]["person"]["auc"] for t in tasks]
        ci = [norm["tasks"][t][k]["person"]["auc_ci"] for t in tasks]
        ax.bar(np.arange(4) + (j - 1) * 0.27, a, 0.27, label=lab,
               yerr=[[x - c[0] for x, c in zip(a, ci)], [c[1] - x for x, c in zip(a, ci)]], capsize=2)
    ax.axhline(0.5, ls="--", color="k", lw=1)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["4-class\nvowels", "vowels\nPD/HC", "/a/\nPD/HC", "text+dial.\nPD/HC"], fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("person AUC")
    ax.set_title("(c) Acquisition-normalized voice (Round 10A)")
    ax.legend(fontsize=6)


def panel_ext(ax, r9b, rob):
    bars = [("R8 model\nspeech", r9b["e1_full_speech"]), ("R8 model\nsilence only", r9b["test1_silence_only"]),
            ("R8 model\nspeech only", r9b["test1b_speech_only"])]
    if rob is not None:
        bars += [("robust\nspeech", rob["R3_italian_exploratory"]["robust"]),
                 ("robust\nsilence only", rob["R3_italian_exploratory"]["silence_bp"])]
    a = [b["auc"] for _, b in bars]
    ci = [b.get("auc_ci", [b["auc"], b["auc"]]) for _, b in bars]
    ax.bar(range(len(bars)), a, color=["C0", "C3", "C2", "C4", "C1"][:len(bars)],
           yerr=[[x - c[0] for x, c in zip(a, ci)], [c[1] - x for x, c in zip(a, ci)]], capsize=3)
    ax.axhline(0.5, ls="--", color="k", lw=1)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("person AUC, Italian PD vs elderly HC")
    ax.set_title("(d) English model on Italian speech (robust = exploratory)")


def main():
    for f in (SUMMARY, FIG):
        if os.path.exists(f):
            raise SystemExit(f"refusing to overwrite {f}")
    perms = {k: load(os.path.join(PAPER, f"permutation1000_{k}.json")) for k, _ in FAMILY}
    lcs = {}
    for f in ("learning_curve_handwriting.json", "learning_curve_voice.json"):
        lcs.update(load(os.path.join(PAPER, f)))
    norm = load(os.path.join(VR, "round10_normalized_metrics.json"))
    r9b = load(os.path.join(VR, "round9b_check_metrics.json"))
    rpath = os.path.join(VR, "round10b_robust_metrics.json")
    rob = load(rpath) if os.path.exists(rpath) else None
    ps = np.array([perms[k]["p_value"] for k, _ in FAMILY])
    adj, ok = holm(ps)
    lines = ["NeuroTrace Round 10 evidence report (rules in paper_round10_report.py docstring)", "",
             "1000-permutation tests (fresh rng 2027; whole pipeline rerun per permutation)"]
    for (k, lab), p, a, s in zip(FAMILY, ps, adj, ok):
        r = perms[k]
        lines.append(f"  {lab:24s} observed AUC {r['observed_auc']:.3f}; null mean {r['null_mean']:.3f}, 95th "
                     f"{r['null_95th']:.3f}, max {r['null_max']:.3f}; p = {p:.4f}; Holm-adjusted p = {a:.4f} "
                     f"({'significant' if s else 'not significant'} at 0.05); Bonferroni k_max = "
                     f"{math.floor(0.05 / p)}")
    lines += ["", "Learning curves (person AUC, mean +/- SD over 5 draws of training persons; 1.0 = full model)"]
    for name, rows in lcs.items():
        lines.append("  " + name + ": " + ", ".join(f"f={f}: {rows[f]['mean']:.3f}+/-{rows[f]['sd']:.3f}"
                                                    for f in sorted(rows, key=float)))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    panel_perm(axs[0, 0], perms)
    panel_lc(axs[0, 1], lcs)
    panel_norm(axs[1, 0], norm)
    panel_ext(axs[1, 1], r9b, rob)
    fig.tight_layout()
    fig.savefig(FIG, dpi=300)
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
