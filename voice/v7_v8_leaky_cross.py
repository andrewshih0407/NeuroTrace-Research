"""V7 LEAKY record-level split (+ old single subject split, 17/17 check) and V8 cross-dataset test.
Checkpoints: v7_<task>_LEAKY, v7_single_split_*, v8_cross_*.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, train_test_split

from common import TASKS, load_ckpt, save_ckpt
from cv_metrics import aligned_proba, fit_model, metrics, strip_private, subject_level, task_table

LEAKY_SEED = 42


def leaky_split(task: str) -> dict:
    name = f"v7_{task}_LEAKY"
    if (done := load_ckpt(name)) is not None:
        return done
    t = task_table(task, "features")
    idx = np.arange(len(t["y"]))
    tr, te = train_test_split(idx, test_size=0.2, random_state=LEAKY_SEED, stratify=t["y"])
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=LEAKY_SEED)   # ungrouped, as in the notebook
    model, bp = fit_model("svm", t["X"][tr], t["y"][tr], None, inner=inner)
    P = aligned_proba(model, t["X"][te], t["classes"])
    shared = set(t["groups"][tr]) & set(t["groups"][te])
    res = {"label": "LEAKY (random record-level split; the same person can be in train and test)",
           "task": task, "best_params": bp, "n_train_recordings": len(tr), "n_test_recordings": len(te),
           "test_persons": int(len(set(t["groups"][te]))),
           "test_persons_also_in_train": int(len(shared)),
           "test_recordings_whose_person_is_in_train": int(sum(g in shared for g in t["groups"][te])),
           "recording_level": strip_private(metrics(t["y"][te], P, t["groups"][te], t["classes"]))}
    save_ckpt(name, res)
    m = res["recording_level"]
    print(f"  LEAKY {task}: rec acc {m['accuracy']:.3f} auc {m['auc']:.3f}; "
          f"{res['test_persons_also_in_train']}/{res['test_persons']} test persons also in train", flush=True)
    return res


def single_group_split(dedup: bool) -> dict:
    name = "v7_single_split_round6_set" if dedup else "v7_single_split_notebook_file_set"
    if (done := load_ckpt(name)) is not None:
        return done
    t = task_table("fourclass_vowels", "features", dedup=dedup)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr, te = next(gss.split(t["X"], t["y"], t["groups"]))
    assert not set(t["groups"][tr]) & set(t["groups"][te])
    model, bp = fit_model("svm", t["X"][tr], t["y"][tr], t["groups"][tr])
    P = aligned_proba(model, t["X"][te], t["classes"])
    subs, ys, ps = subject_level(t["y"][te], P, t["groups"][te])
    sm = strip_private(metrics(ys, ps, subs, t["classes"]))
    res = {"file_set": ("Round 6 set (V2 near-duplicates removed)" if dedup
                        else "notebook file set (all *.wav >= 1 s; only MD5 duplicates would be removed: none)"),
           "n_recordings": len(t["y"]), "best_params": bp, "test_persons": int(len(subs)),
           "test_recordings": int(len(te)), "subject_correct": sm["correct"],
           "reproduces_17_of_17": sm["correct"] == "17/17", "subject_level": sm,
           "recording_level": strip_private(metrics(t["y"][te], P, t["groups"][te], t["classes"]))}
    save_ckpt(name, res)
    print(f"  single split ({res['file_set'][:20]}): subject {sm['correct']}", flush=True)
    return res


def cross(train_task: str, test_task: str, name: str) -> dict:
    if (done := load_ckpt(name)) is not None:
        return done
    tr = task_table(train_task, "features", vowel="a")
    te = task_table(test_task, "features", vowel="a")
    assert list(tr["classes"]) == list(te["classes"]) == ["HC", "PD"]
    model, bp = fit_model("svm", tr["X"], tr["y"], tr["groups"])
    P = aligned_proba(model, te["X"], te["classes"])
    subs, ys, ps = subject_level(te["y"], P, te["groups"])
    res = {"train": f"{train_task} (/a/ only)", "test": f"{test_task} (/a/ only)", "best_params": bp,
           "n_train_recordings": len(tr["y"]), "n_train_persons": int(len(set(tr["groups"]))),
           "train_sample_rates": sorted({int(x) for x in task_table(train_task, 'conditions', vowel='a')["X"][:, 4]}),
           "test_sample_rates": sorted({int(x) for x in task_table(test_task, 'conditions', vowel='a')["X"][:, 4]}),
           "subject_level": strip_private(metrics(ys, ps, subs, te["classes"])),
           "recording_level": strip_private(metrics(te["y"], P, te["groups"], te["classes"]))}
    save_ckpt(name, res)
    print(f"  cross {name}: subject auc {res['subject_level']['auc']:.3f}", flush=True)
    return res


def main() -> None:
    out = {"leaky": {task: leaky_split(task) for task in TASKS},
           "single_split_round6_set": single_group_split(True),
           "single_split_notebook_file_set": single_group_split(False),
           "cross_ahh_to_vowels": cross("ahh_pd_vs_hc", "vowels_pd_vs_hc", "v8_cross_ahh_to_vowels"),
           "cross_vowels_to_ahh": cross("vowels_pd_vs_hc", "ahh_pd_vs_hc", "v8_cross_vowels_to_ahh")}
    save_ckpt("v7_v8_summary", out)
    print("V7/V8 done")


if __name__ == "__main__":
    main()
