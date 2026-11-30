"""V5 primary grouped nested CV (SVM, LogReg C=1, majority) and V6 confound tests
(V6a conditions-only, V6b ablation without duration/RMS, V6c per-class condition table).
Each (task, run) is checkpointed as checkpoints/cv_<task>_<run>.json, so a crash resumes.
"""
from __future__ import annotations

import statistics
import time
from collections import defaultdict

import numpy as np

from common import AUC_CONFOUND, TASKS, list_recordings, load_ckpt, save_ckpt
from cv_metrics import evaluate_cv, grouped_cv, mcnemar_exact, strip_private, task_table

RUNS = {  # run name -> (feature set, model kind)
    "svm": ("features", "svm"),
    "logreg": ("features", "logreg"),
    "majority": ("features", "majority"),
    "conditions_only_svm": ("conditions", "svm"),
    "ablation_no_duration_rms_svm": ("ablation", "svm"),
}


def run_one(task: str, run: str) -> dict:
    name = f"cv_{task}_{run}"
    done = load_ckpt(name)
    if done is not None:
        return done
    fs, kind = RUNS[run]
    t = task_table(task, fs)
    t0 = time.time()
    cv = grouped_cv(t, kind)
    res = {"task": task, "run": run, "feature_set": fs, "feature_names": t["feature_names"], "model": kind,
           "n_features": int(t["X"].shape[1]), "evaluation": evaluate_cv(t, cv),
           "best_params_per_fold": cv["best_params"], "n_outer_folds": cv["n_outer_folds"],
           "leakage_assert": cv["leakage_assert"], "seconds": round(time.time() - t0, 1),
           "proba_mean": cv["proba_mean"], "paths": t["paths"], "groups": t["groups"].tolist(),
           "labels": t["y"].tolist()}
    save_ckpt(name, res)
    ev = res["evaluation"]["subject_level"]
    print(f"  {task:18s} {run:30s} subj acc {ev['accuracy']:.3f} auc {ev['auc']:.3f} "
          f"({res['seconds']} s)", flush=True)
    return res


def compare(task: str, results: dict) -> dict:
    ref = results["svm"]["evaluation"]
    out = {}
    for run, r in results.items():
        if run == "svm":
            continue
        out[run] = {lvl: mcnemar_exact(ref[lvl]["_correct_vector"], r["evaluation"][lvl]["_correct_vector"])
                    for lvl in ("subject_level", "recording_level")}
    return out


def condition_table() -> list[dict]:
    v0, v4, v2 = load_ckpt("v0_inventory"), load_ckpt("v4_features"), load_ckpt("v2_duplicates")
    dropped = set(v2["files_dropped_as_duplicates"])
    info = {f["path"]: f for f in v0["files"]}
    groups = defaultdict(list)
    for r in list_recordings():
        c = v4["rows"][r["path"]]["conditions"]
        if r["path"] in dropped or c is None:
            continue
        groups[(r["dataset"], r["label"])].append((info[r["path"]], c))
    rows = []
    for (ds, lab), items in sorted(groups.items()):
        rows.append({"dataset": ds, "label": lab, "recordings": len(items),
                     "sample_rates": sorted({i["sr"] for i, _ in items}),
                     "bit_depth": sorted({i["subtype"] for i, _ in items}),
                     "duration_median_s": statistics.median(c[0] for _, c in items),
                     "duration_min_s": min(c[0] for _, c in items), "duration_max_s": max(c[0] for _, c in items),
                     "noise_floor_median": statistics.median(c[5] for _, c in items),
                     "rms_mean_median": statistics.median(c[1] for _, c in items),
                     "peak_median": statistics.median(c[3] for _, c in items)})
    return rows


def main() -> None:
    summary = {}
    for task in TASKS:
        print(f"Task {task}", flush=True)
        results = {run: run_one(task, run) for run in RUNS}
        prim = results["svm"]["evaluation"]["subject_level"]["auc"]
        cond = results["conditions_only_svm"]["evaluation"]["subject_level"]["auc"]
        abl = results["ablation_no_duration_rms_svm"]["evaluation"]["subject_level"]["auc"]
        summary[task] = {
            "runs": {run: strip_private({k: v for k, v in r.items() if k not in ("proba_mean", "paths", "groups", "labels")})
                     for run, r in results.items()},
            "mcnemar_vs_svm": compare(task, results),
            "v6a_conditions_only_subject_auc": cond,
            "v6a_verdict": ("recording conditions alone predict the label" if cond >= AUC_CONFOUND
                            else "conditions-only AUC below the 0.75 rule"),
            "v6b_subject_auc_change_ablation_minus_primary": abl - prim,
        }
    save_ckpt("v5_v6_summary", {"tasks": summary, "v6c_condition_table": condition_table()})
    print("V5/V6 done")


if __name__ == "__main__":
    main()
