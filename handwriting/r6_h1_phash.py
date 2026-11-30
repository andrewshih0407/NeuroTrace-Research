"""
H1: perceptual-hash near-duplicate audit across HandPD meander, HandPD spiral, Zham spiral,
Zham wave and NewHandPD (meander + spiral as downloaded, before any dedupe). Flags pairs with
Hamming <= 6. Union-find merges person IDs joined by a cross-person pair; model A is rerun on
the merged grouping for every cohort and reported beside the original grouping.
Checkpoints: _round6_partial/h1_phash.json (+ h1_merged_<cohort>.json).
"""
import os
from collections import Counter, defaultdict

import imagehash
import numpy as np
from PIL import Image

import evaluate_cv
from common.dataio import list_folder
from r6_common import IMAGE_COHORTS, N_BOOT, PHASH_MAX, REPEATS, load, log, namespace, save
from round4 import NEW, block, fused_A, new_subject, oof_A_per_repeat
from round5 import load_cohort, subject_level


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def image_table():
    rows = []
    for c in IMAGE_COHORTS:
        d = load_cohort(c)
        for p, y, g in zip(d["paths"], d["y"], d["g"]):
            rows.append({"path": p, "cohort": c, "label": int(y), "person": f"{namespace(c)}:{g}"})
    for (kind, label), folder in NEW.items():
        paths, _ = list_folder(folder, label)
        for p in paths:
            rows.append({"path": p, "cohort": f"newhandpd_{kind}", "label": int(label),
                         "person": f"newhandpd:{new_subject(os.path.basename(p))}"})
    return rows


def hamming_pairs(bits, max_d):
    """bits: (N, 64) uint8 in {0,1}. Returns (i, j, d) for i < j with d <= max_d."""
    b = bits.astype(np.int32)
    same = b @ b.T + (1 - b) @ (1 - b).T
    d = 64 - same
    i, j = np.nonzero(np.triu(d <= max_d, k=1))
    return [(int(a), int(c), int(d[a, c])) for a, c in zip(i, j)]


def run_hashing():
    rows = image_table()
    log(f"H1: hashing {len(rows)} images")
    bits = np.zeros((len(rows), 64), dtype=np.uint8)
    for k, r in enumerate(rows):
        h = imagehash.phash(Image.open(r["path"]).convert("RGB"), hash_size=8)
        bits[k] = h.hash.astype(np.uint8).ravel()
        r["phash"] = str(h)
    pairs = hamming_pairs(bits, PHASH_MAX)
    uf = UnionFind()
    recs = []
    for i, j, d in pairs:
        a, b = rows[i], rows[j]
        rec = {"hamming": d, "a": a["path"], "b": b["path"], "cohort_a": a["cohort"], "cohort_b": b["cohort"],
               "person_a": a["person"], "person_b": b["person"], "label_a": a["label"], "label_b": b["label"],
               "different_person": a["person"] != b["person"], "different_label": a["label"] != b["label"],
               "same_cohort": a["cohort"] == b["cohort"]}
        recs.append(rec)
        if rec["different_person"]:
            uf.union(a["person"], b["person"])
    persons = sorted({r["person"] for r in rows})
    groups = defaultdict(list)
    for p in persons:
        groups[uf.find(p)].append(p)
    merged = {k: v for k, v in groups.items() if len(v) > 1}
    nh_flag = sorted({r[f"person_{s}"].split(":", 1)[1] for r in recs if r["different_person"]
                      for s, o in (("a", "b"), ("b", "a"))
                      if r[f"person_{s}"].startswith("newhandpd:") and r[f"person_{o}"].startswith("handpd:")})
    out = {"n_images": len(rows), "images_per_cohort": dict(Counter(r["cohort"] for r in rows)),
           "n_flagged_pairs": len(recs),
           "flagged_by_cohort_pair": dict(Counter("|".join(sorted((r["cohort_a"], r["cohort_b"]))) for r in recs)),
           "n_flagged_different_person": sum(r["different_person"] for r in recs),
           "n_flagged_different_label": sum(r["different_label"] for r in recs),
           "flagged_different_person_or_label": [r for r in recs if r["different_person"] or r["different_label"]],
           "hamming_histogram": dict(Counter(r["hamming"] for r in recs)),
           "merged_person_groups": merged, "person_group": {p: uf.find(p) for p in persons},
           "newhandpd_subjects_near_dup_of_handpd": nh_flag,
           "all_flagged_pairs": recs}
    save("h1_phash", out)
    log(f"  flagged {len(recs)} pairs, {out['n_flagged_different_person']} cross-person, "
        f"{out['n_flagged_different_label']} cross-label; merged groups {len(merged)}")
    log(f"  by cohort pair: {out['flagged_by_cohort_pair']}")
    return out


def merged_model_a(h1):
    """Model A on the merged grouping, every cohort (+ fusion), original images."""
    res, reps = {}, {}
    cohorts = {}
    for c in IMAGE_COHORTS:
        d = load_cohort(c)
        g_orig = d["g"]
        g_new = np.array([h1["person_group"][f"{namespace(c)}:{g}"] for g in g_orig])
        changed = len(set(g_new)) != len(set(g_orig))
        name = f"h1_merged_{c}"
        if (done := load(name)) is None:
            done = {"grouping_changed": bool(changed), "n_groups_original": int(len(set(g_orig))),
                    "n_groups_merged": int(len(set(g_new))),
                    "largest_merged_group_images": int(max(Counter(g_new).values())),
                    "mixed_label_groups": [str(k) for k in set(g_new) if len(set(d["y"][g_new == k])) > 1]}
            try:
                X = evaluate_cv.embeddings(c, d["paths"])
                r = oof_A_per_repeat(X, d["y"], g_new, REPEATS)
                sy, sp = subject_level({"paths": d["paths"], "y": d["y"], "g": g_new}, r)
                done.update({"merged": block(sy, sp, (sp >= 0.5).astype(int), N_BOOT),
                             "reps": np.asarray(r).tolist()})
            except ValueError as e:   # grouped CV not computable on this grouping
                done.update({"merged": None, "not_computable": str(e)})
            save(name, done)
        res[c] = {k: v for k, v in done.items() if k != "reps"}
        cohorts[c] = {"y": d["y"], "g": g_new}
        if done.get("merged") is None:
            log(f"  merged grouping {c}: groups {done['n_groups_original']} -> {done['n_groups_merged']}: "
                f"NOT COMPUTABLE ({done['not_computable'][:80]})")
            continue
        reps[c] = [np.asarray(x) for x in done["reps"]]
        log(f"  merged grouping {c}: groups {done['n_groups_original']} -> {done['n_groups_merged']}, "
            f"AUC {done['merged']['auc']:.4f}")
    m, s = cohorts["meander"], cohorts["handpd_spiral"]
    if "meander" not in reps or "handpd_spiral" not in reps:
        res["fusion"] = {"merged": None, "note": "not computable: a HandPD merged grouping could not be cross-validated"}
    elif set(m["g"]) == set(s["g"]):
        _subs, sy, sp = fused_A(reps["meander"], reps["handpd_spiral"], m, s)
        res["fusion"] = {"merged": block(sy, sp, (sp >= 0.5).astype(int), N_BOOT)}
    else:
        res["fusion"] = {"merged": None, "note": "meander and spiral merged groupings differ; fusion not defined"}
    return res


def main():
    h1 = load("h1_phash") or run_hashing()
    if (m := load("h1_merged_summary")) is None:
        m = merged_model_a(h1)
        save("h1_merged_summary", m)
    return h1, m


if __name__ == "__main__":
    main()
