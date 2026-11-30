"""Round 7 V7: assemble fold checkpoints into results/round7_voice_summary.txt, round7_voice_metrics.json and
the figures fig_r7_voice_candidates.png, fig_r7_fourclass_cm.png. Refuses to overwrite existing outputs.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, SEEDS, load_ckpt  # noqa: E402
from cv_metrics import mcnemar_exact, metrics, strip_private, subject_level  # noqa: E402
from r7_common import FAMILIES, FUSION_TASK, METRICS, PRIMARY_TASKS, R7_CKPT, SUMMARY, json_default  # noqa: E402
from r7_select import fold_file, load_task  # noqa: E402

FIG_CAND = RESULTS / "fig_r7_voice_candidates.png"
FIG_CM = RESULTS / "fig_r7_fourclass_cm.png"
NOTE = "not a selection-free estimate"


# ---- assembling ---------------------------------------------------------------------
def person_oof(d: dict, task: str, key: str):
    """Per repeat person probabilities for 'selected', a family name or 'ablation'. None when absent."""
    subs = np.unique(d["g_win"])
    reps = []
    for seed in SEEDS:
        P = np.full((len(subs), len(d["classes"])), np.nan)
        for k in range(5):
            f = json.loads(fold_file(task, seed, k).read_text(encoding="utf-8"))
            te = np.asarray(f["test_windows"])
            if key == "selected":
                pw = np.asarray(f["family_probs"][f["selected"]["family"]])
            elif key == "ablation":
                a = f["ablation"]
                pw = np.asarray(a["probs"]) if a["applicable"] else np.asarray(f["family_probs"][a["family"]])
            else:
                pw = np.asarray(f["family_probs"][key])
            g = d["g_win"][te]
            for s in np.unique(g):
                P[np.searchsorted(subs, s)] = pw[g == s].mean(axis=0)
        assert not np.isnan(P).any(), f"{task}/{key}: person without OOF score"
        reps.append(P)
    ys = np.array([d["y_win"][d["g_win"] == s][0] for s in subs])
    return subs, ys, reps


def folds(task: str) -> list[dict]:
    return [json.loads(fold_file(task, s, k).read_text(encoding="utf-8")) for s in SEEDS for k in range(5)]


def round6_svm_persons(task: str):
    c = load_ckpt(f"cv_{task}_svm")
    subs, ys, ps = subject_level(np.asarray(c["labels"]), np.asarray(c["proba_mean"]), np.asarray(c["groups"]))
    return subs, ys, ps, c["evaluation"]["subject_level"]


def correct_vec(ys, ps, classes):
    if len(classes) == 2:
        pred = np.where(ps[:, 1] >= 0.5, classes[1], classes[0])
    else:
        pred = np.asarray(classes)[ps.argmax(axis=1)]
    return (pred == ys).astype(int)


def task_results(task: str) -> dict:
    d = load_task(task)
    cls = d["classes"]
    fl = folds(task)
    out = {"n_recordings": len(d["paths"]), "n_windows": int(len(d["y_win"])),
           "n_persons_with_windows": int(len(np.unique(d["g_win"]))),
           "n_recordings_without_full_window": d["n_recordings_without_window"],
           "windows_per_person_median": float(np.median(np.unique(d["g_win"], return_counts=True)[1])),
           "selection_counts": {f: sum(x["selected"]["family"] == f for x in fl) for f in FAMILIES},
           "selected_per_fold": [{"seed": x["seed"], "fold": x["fold"], **x["selected"]} for x in fl],
           "families": {}}
    subs, ys, reps = person_oof(d, task, "selected")
    ps = np.mean(reps, axis=0)
    out["selected"] = metrics(ys, ps, subs, cls)
    sel_correct = correct_vec(ys, ps, cls)
    out["_selected_person_probs"] = {"persons": subs, "labels": ys, "probs": ps, "per_repeat": reps}
    for f in FAMILIES:
        _s, _y, r = person_oof(d, task, f)
        m = metrics(ys, np.mean(r, axis=0), subs, cls)
        m["note"] = NOTE
        m["inner_bal_acc_mean"] = float(np.mean([x["best_by_family"][f]["inner_bal_acc"] for x in fl]))
        m["configs_per_fold"] = [x["best_by_family"][f]["config"] for x in fl]
        out["families"][f] = m
    # Round 6 unsegmented V-A (same persons, same outer folds)
    s6, y6, p6, m6 = round6_svm_persons(task)
    assert list(s6) == list(subs), "person sets differ from Round 6"
    out["round6_unsegmented_VA_svm"] = strip_private(m6)
    out["selected"]["mcnemar_vs_round6_unsegmented_VA"] = mcnemar_exact(sel_correct, correct_vec(y6, p6, cls))
    # confound checks
    r6 = json.loads((RESULTS / "round6_voice_metrics.json").read_text(encoding="utf-8"))["v5_v6"]["tasks"][task]
    out["confound"] = {"round6_conditions_only_subject_auc": r6["v6a_conditions_only_subject_auc"],
                       "round6_verdict": r6["v6a_verdict"]}
    _s, _y, ra = person_oof(d, task, "ablation")
    abl = metrics(ys, np.mean(ra, axis=0), subs, cls)
    abl["folds_with_removable_features"] = sum(x["ablation"]["applicable"] for x in fl)
    abl["n_features_per_fold"] = [x["ablation"].get("n_features") for x in fl]
    abl["mcnemar_vs_selected"] = mcnemar_exact(sel_correct, correct_vec(ys, np.mean(ra, axis=0), cls))
    out["confound"]["selected_without_duration_rms_loudness"] = abl
    return out


def fusion_results() -> dict:
    """text_pd_vs_hc + dialogue_pd_vs_hc selected models: per repeat mean person log-odds, then mean prob."""
    dt, dd = load_task("text_pd_vs_hc"), load_task(FUSION_TASK)
    st, yt, rt = person_oof(dt, "text_pd_vs_hc", "selected")
    sd, yd, rd = person_oof(dd, FUSION_TASK, "selected")
    both = sorted(set(st) & set(sd))
    it, idd = [list(st).index(s) for s in both], [list(sd).index(s) for s in both]
    lab_t, lab_d = yt[it], yd[idd]
    assert (lab_t == lab_d).all(), "label mismatch between ReadText and dialogue"
    lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))  # noqa: E731
    probs = []
    for a, b in zip(rt, rd):
        z = (lg(a[it, 1]) + lg(b[idd, 1])) / 2
        probs.append(1 / (1 + np.exp(-z)))
    p = np.mean(probs, axis=0)
    P = np.column_stack([1 - p, p])
    cls = dt["classes"]
    out = {"persons_in_both": len(both), "persons_text_only": len(set(st) - set(sd)),
           "persons_dialogue_only": len(set(sd) - set(st)),
           "fused": metrics(lab_t, P, np.asarray(both), cls),
           "dialogue_selected": metrics(yd, np.mean(rd, axis=0), sd, cls),
           "dialogue_selection_counts": {f: sum(x["selected"]["family"] == f for x in folds(FUSION_TASK))
                                         for f in FAMILIES}}
    pt = np.mean(rt, axis=0)[it]
    out["text_selected_same_persons"] = metrics(lab_t, pt, np.asarray(both), cls)
    out["fused"]["mcnemar_vs_text_selected"] = mcnemar_exact(correct_vec(lab_t, P, cls), correct_vec(lab_t, pt, cls))
    return out


# ---- text ----------------------------------------------------------------------------
def fmt(m: dict) -> str:
    s = f"acc {m['accuracy']:.3f} [{m['accuracy_ci_clopper_pearson'][0]:.3f}, {m['accuracy_ci_clopper_pearson'][1]:.3f}] ({m['correct']}), floor {m['majority_floor']:.3f}"
    if "balanced_accuracy" in m:
        s += f", bal acc {m['balanced_accuracy']:.3f}"
    else:
        s += f", sens {m['sensitivity']:.3f}, spec {m['specificity']:.3f}"
    if m.get("auc") is not None:
        s += f", AUC {m['auc']:.3f} [{m['auc_ci'][0]:.3f}, {m['auc_ci'][1]:.3f}]"
    return s


def mc(x: dict) -> str:
    return f"{x['reference_only_correct']} vs {x['other_only_correct']}, exact p = {x['p_exact_two_sided']:.4f}"


def provenance(app: dict) -> list[str]:
    return [
        "NeuroTrace Round 7 - PART V7 (voice) summary", "=" * 60, "", "PROVENANCE",
        "This analysis plan (Round 7, PART V7) was fixed before running. No rule, threshold, feature, fold or",
        "metric was changed after seeing results. Every number is reported, including worse ones. No earlier",
        "result file was overwritten (Round 7 files are new; caches in checkpoints/round7).",
        "Pre-stated choices where the plan was silent are in scripts/r7_common.py (docstring), written before",
        "any Round 7 voice number existed. One was amended before any feature was extracted: CPPS uses Praat's",
        "'Robust' trend fit instead of 'Robust slow' (12.3 s per window, about 17 h in total; 'Robust' 0.13 s).",
        "Round-5 reference substitution (carried from Round 6): Round 5 result files are not on this laptop;",
        "results_cv/_round5_partial/analysis1.json is the Round-5 reference for the handwriting part.",
        "Model selection: every candidate configuration is compared ONLY by an inner GroupKFold(3) (persons) on",
        "each outer training fold (person-level balanced accuracy); the winner is refit on the outer training",
        "fold and scored on the outer test fold. Outer folds = StratifiedGroupKFold(5) x 3, seeds 42-44, built",
        "on recordings exactly as Round 6, so the person folds equal Round 6's. GPU (RTX 5060) used for V-D.",
        f"Schedule: run on {date.today().isoformat()}.", "",
        "APP.PY FIX",
        "  app.py's voice extract_features now calls extract_features_for_file from neurotrace_rerun.py (loaded",
        "  verbatim from its source; that script runs its analysis on import) + 3 zero columns. The old app.py",
        "  is kept as app_before_round7.py. Verification on the Round 6 V4 files (deployed models):",
        *[f"    {e['dataset']}/{e['label']} {e['deployed_model']}: max |feature diff| vs Round 6 cache "
          f"{e['max_abs_diff_app_vs_round6_cache']:.3g}; prediction app {e['pred_app']} vs cache "
          f"{e['pred_round6_cache']}; max |prob diff| {e['max_abs_proba_diff']:.3g}" for e in app["files"]],
        f"  => same prediction on all {len(app['files'])} checks: {app['all_same_prediction']}.",
        "  Remaining limitation: the training extractor drops the first 33 s only when the file path contains",
        "  'ReadText'; an uploaded file's temp path never does, so an uploaded reading is used whole.", ""]


def write(res: dict, fus: dict, app: dict) -> None:
    L = provenance(app)
    L += ["WINDOWS (1.0 s, non-overlapping, after leading/trailing silence trim at 30 dB)"]
    for t, r in res.items():
        L.append(f"  {t}: {r['n_recordings']} recordings, {r['n_windows']} windows, {r['n_persons_with_windows']} "
                 f"persons, median {r['windows_per_person_median']:.0f} windows/person, "
                 f"{r['n_recordings_without_full_window']} recordings without a full window")
    L += ["", "PRIMARY: NESTED SELECTED MODEL (persons; threshold 0.5 / argmax)"]
    for t, r in res.items():
        L += [f"  [{t}]",
              f"    selected model         {fmt(r['selected'])}",
              f"    Round 6 unsegmented V-A {fmt(r['round6_unsegmented_VA_svm'])}",
              f"    McNemar selected vs Round 6 unsegmented V-A: {mc(r['selected']['mcnemar_vs_round6_unsegmented_VA'])}",
              "    families picked in the 15 outer folds: "
              + ", ".join(f"{f} {n}" for f, n in r["selection_counts"].items() if n)]
        if "per_class_recall" in r["selected"]:
            L.append(f"    per-class recall {({k: round(v, 3) for k, v in r['selected']['per_class_recall'].items()})}; "
                     f"confusion rows=true {r['selected']['class_order']}: {r['selected']['confusion_rows_true_cols_pred']}")
    L += ["", f"CANDIDATE TABLE (each family's own outer-CV result, inner-tuned grid; {NOTE.upper()})"]
    for t, r in res.items():
        L.append(f"  [{t}]")
        for f, m in r["families"].items():
            L.append(f"    {f:18s} {fmt(m)}; mean inner bal acc {m['inner_bal_acc_mean']:.3f}")
    L += ["", "CONFOUND CHECKS (selected model of each task)"]
    for t, r in res.items():
        c = r["confound"]
        a = c["selected_without_duration_rms_loudness"]
        L += [f"  [{t}] Round 6 conditions-only AUC {c['round6_conditions_only_subject_auc']:.3f} ({c['round6_verdict']})",
              f"    selected refit without duration/RMS/loudness features: {fmt(a)}",
              f"    folds where the selected family had such features: {a['folds_with_removable_features']}/15 "
              f"(V-B and V-D have none; those folds keep the selected model unchanged. wav2vec2's feature "
              f"extractor normalises each window to zero mean / unit variance, WavLM-base-plus's does not)",
              f"    McNemar vs selected: {mc(a['mcnemar_vs_selected'])}"]
    L += ["", "WITHIN-PERSON TASK FUSION (secondary): KCL ReadText + SpontaneousDialogue, mean person log-odds",
          f"  persons in both {fus['persons_in_both']}, ReadText only {fus['persons_text_only']}, dialogue only "
          f"{fus['persons_dialogue_only']}",
          f"  dialogue selected model alone {fmt(fus['dialogue_selected'])}",
          "  dialogue families picked: " + ", ".join(f"{f} {n}" for f, n in fus["dialogue_selection_counts"].items() if n),
          f"  ReadText selected, same persons {fmt(fus['text_selected_same_persons'])}",
          f"  fused                         {fmt(fus['fused'])}",
          f"  McNemar fused vs ReadText: {mc(fus['fused']['mcnemar_vs_text_selected'])}",
          "", "FIGURES: results\\fig_r7_voice_candidates.png, results\\fig_r7_fourclass_cm.png"]
    SUMMARY.write_text("\n".join(L) + "\n", encoding="utf-8")


def figures(res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    tab = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    names = ["Round 6\nunsegmented"] + [f.replace("_", "\n", 1) for f in FAMILIES] + ["SELECTED"]
    for ax, (t, r) in zip(axes.ravel(), res.items()):
        blocks = [r["round6_unsegmented_VA_svm"]] + [r["families"][f] for f in FAMILIES] + [r["selected"]]
        v = np.array([b["auc"] for b in blocks])
        err = np.array([[b["auc"] - b["auc_ci"][0], b["auc_ci"][1] - b["auc"]] for b in blocks]).T
        colors = [tab[7]] + [tab[0]] * len(FAMILIES) + [tab[3]]
        ax.bar(np.arange(len(blocks)), v, yerr=err, capsize=2, color=colors)
        ax.axhline(0.5, color="grey", linestyle=":", linewidth=1)
        ax.set_xticks(np.arange(len(blocks)), names, fontsize=6, rotation=90)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{t} (persons; macro OvR AUC)" if t == "fourclass_vowels" else f"{t} (persons)", fontsize=9)
        ax.set_ylabel("AUC (95% participant bootstrap CI)", fontsize=8)
    fig.suptitle("Round 7 voice: candidates (blue, not selection-free) and the nested selected model (red)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_CAND, dpi=600)
    plt.close(fig)
    r = res["fourclass_vowels"]["selected"]
    cm = np.asarray(r["confusion_rows_true_cols_pred"])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(4), r["class_order"]); ax.set_yticks(range(4), r["class_order"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Four-class vowels, selected model, persons (n={cm.sum()})\nacc {r['accuracy']:.3f}, "
                 f"bal acc {r['balanced_accuracy']:.3f}", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIG_CM, dpi=600)
    plt.close(fig)


def main() -> None:
    for p in (SUMMARY, METRICS, FIG_CAND, FIG_CM):
        if p.exists():
            sys.exit(f"refusing to overwrite {p}")
    res = {t: task_results(t) for t in PRIMARY_TASKS}
    fus = fusion_results()
    app = json.loads((R7_CKPT / "app_verify.json").read_text(encoding="utf-8"))
    write(res, fus, app)
    figures(res)
    payload = {"provenance": provenance(app)[3:14], "app_fix": app,
               "tasks": {t: strip_private(r) for t, r in res.items()},
               "person_scores_selected": {t: r["_selected_person_probs"] for t, r in res.items()},
               "fusion": strip_private(fus)}
    METRICS.write_text(json.dumps(payload, indent=1, default=json_default), encoding="utf-8")
    print(SUMMARY.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
