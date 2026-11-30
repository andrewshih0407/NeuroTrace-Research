"""V2 duplicate audit (MD5 + log-mel near-duplicates, union-find) and V3 speaker-ID parsing.

Outputs checkpoints v2_duplicates (flagged pairs, kept/dropped files, merged person groups)
and v3_ids (persons per class per task). V3 stops the pipeline if > 2% of files are unparsed.
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict

import librosa
import numpy as np

from common import (EXPECTED_PERSONS, FP_HOP, FP_MIN_FRAMES, FP_NFFT, FP_NMELS, FP_R, FP_SR, FP_TRIM_DB,
                    TASKS, list_recordings, load_ckpt, md5, save_ckpt)

VARIANT_PRIORITY = {"base": 0, "clean": 1, "LF": 2}
DATASET_PRIORITY = {"figshare_vowels": 0, "ahh_figshare": 1, "kcl_ReadText": 2, "kcl_SpontaneousDialogue": 3}


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def person_key(r: dict) -> str | None:
    return f"{r['source']}:{r['label']}_{r['sid']}" if r["sid"] else None


def fingerprint(path: str) -> np.ndarray:
    y, _ = librosa.load(path, sr=FP_SR, mono=True)
    if len(y) > 0:
        y, _ = librosa.effects.trim(y, top_db=FP_TRIM_DB)
    if len(y) < FP_NFFT:
        return np.zeros((FP_NMELS, 0), dtype=np.float32)
    m = librosa.feature.melspectrogram(y=y, sr=FP_SR, n_fft=FP_NFFT, hop_length=FP_HOP, n_mels=FP_NMELS)
    return librosa.power_to_db(m, ref=1.0).astype(np.float32)


def near_duplicate_pairs(fps: list[np.ndarray]) -> tuple[list[tuple[int, int, float, int]], int, int]:
    lens = np.array([f.shape[1] for f in fps])
    flagged, scored, skipped = [], 0, 0
    n = len(fps)
    for i in range(n):
        if lens[i] < FP_MIN_FRAMES:
            skipped += n - i - 1
            continue
        for j in range(i + 1, n):
            t = min(lens[i], lens[j])
            if t < FP_MIN_FRAMES:
                skipped += 1
                continue
            a = fps[i][:, :t].ravel()
            b = fps[j][:, :t].ravel()
            a = a - a.mean()
            b = b - b.mean()
            den = np.sqrt((a @ a) * (b @ b))
            r = float(a @ b / den) if den > 0 else 0.0
            scored += 1
            if r >= FP_R:
                flagged.append((i, j, r, int(t)))
        if i % 100 == 0:
            print(f"  fingerprint pairs: row {i}/{n}, flagged so far {len(flagged)}", flush=True)
    return flagged, scored, skipped


def run_v2() -> dict:
    rows = list_recordings()
    print(f"V2: {len(rows)} audio files")
    hashes = [md5(r["path"]) for r in rows]
    by_hash = defaultdict(list)
    for i, h in enumerate(hashes):
        by_hash[h].append(i)
    md5_pairs = [(g[a], g[b]) for g in by_hash.values() if len(g) > 1 for a in range(len(g)) for b in range(a + 1, len(g))]
    print(f"  exact MD5 duplicate pairs: {len(md5_pairs)}")
    fps = [fingerprint(r["path"]) for r in rows]
    flagged, scored, skipped = near_duplicate_pairs(fps)
    file_uf, person_uf = UnionFind(), UnionFind()
    all_pairs = [(i, j, 1.0, -1, "md5") for i, j in md5_pairs] + [(i, j, r, t, "logmel") for i, j, r, t in flagged]
    pair_records = []
    for i, j, r, t, kind in all_pairs:
        a, b = rows[i], rows[j]
        file_uf.union(i, j)
        pa, pb = person_key(a), person_key(b)
        if pa and pb:
            person_uf.union(pa, pb)
        pair_records.append({"kind": kind, "r": r, "aligned_frames": t, "a": a["path"], "b": b["path"],
                             "dataset_a": a["dataset"], "dataset_b": b["dataset"], "person_a": pa, "person_b": pb,
                             "label_a": a["label"], "label_b": b["label"],
                             "different_person": pa != pb, "different_dataset": a["dataset"] != b["dataset"],
                             "different_label": a["label"] != b["label"], "variant_a": a["variant"],
                             "variant_b": b["variant"]})
    clusters = defaultdict(list)
    for i in range(len(rows)):
        clusters[file_uf.find(i)].append(i)
    dropped = []
    for members in clusters.values():
        if len(members) < 2:
            continue
        keep = min(members, key=lambda k: (VARIANT_PRIORITY.get(rows[k]["variant"], 9),
                                           DATASET_PRIORITY[rows[k]["dataset"]], rows[k]["path"]))
        dropped += [rows[k]["path"] for k in members if k != keep]
    persons = {person_key(r) for r in rows if person_key(r)}
    person_group = {p: person_uf.find(p) for p in sorted(persons)}
    merged = {g: sorted(p for p, gg in person_group.items() if gg == g) for g in set(person_group.values())}
    merged = {g: m for g, m in merged.items() if len(m) > 1}
    kinds = Counter(p["kind"] for p in pair_records)
    out = {
        "n_files": len(rows), "md5_duplicate_pairs": len(md5_pairs), "logmel_pairs_scored": scored,
        "logmel_pairs_not_scored_too_short": skipped, "logmel_flagged_pairs": len(flagged),
        "flag_counts_by_kind": dict(kinds),
        "flagged_by_dataset_pair": dict(Counter(f"{p['dataset_a']}|{p['dataset_b']}" for p in pair_records)),
        "flagged_by_variant_pair": dict(Counter(f"{p['variant_a']}|{p['variant_b']}" for p in pair_records)),
        "flagged_different_person": [p for p in pair_records if p["different_person"]],
        "flagged_different_dataset": [p for p in pair_records if p["different_dataset"]],
        "flagged_different_label": [p for p in pair_records if p["different_label"]],
        "n_flagged_different_person": sum(p["different_person"] for p in pair_records),
        "n_flagged_different_dataset": sum(p["different_dataset"] for p in pair_records),
        "n_flagged_different_label": sum(p["different_label"] for p in pair_records),
        "files_dropped_as_duplicates": sorted(dropped), "n_files_dropped": len(dropped),
        "person_group": person_group, "merged_person_groups": merged,
        "fingerprint_frames_per_file": {r["path"]: int(f.shape[1]) for r, f in zip(rows, fps)},
        "all_flagged_pairs": pair_records,
    }
    save_ckpt("v2_duplicates", out)
    print({k: v for k, v in out.items() if not isinstance(v, (list, dict))})
    print("  by dataset pair:", out["flagged_by_dataset_pair"], " by variant pair:", out["flagged_by_variant_pair"])
    print("  merged person groups:", len(merged))
    return out


def run_v3(v2: dict) -> dict:
    rows = list_recordings()
    dropped = set(v2["files_dropped_as_duplicates"])
    unparsed = [r["path"] for r in rows if not r["sid"]]
    frac = len(unparsed) / len(rows)
    out = {"n_files": len(rows), "n_unparsed": len(unparsed), "fraction_unparsed": frac, "unparsed_files": unparsed}
    print(f"V3: unparsed {len(unparsed)}/{len(rows)} = {frac:.2%}")
    for p in unparsed:
        print("   UNPARSED", p)
    if frac > 0.02:
        save_ckpt("v3_ids_FAILED", out)
        sys.exit("V3 STOP: more than 2% of files have no parsed speaker ID")
    per_task = {}
    for task, spec in TASKS.items():
        kept = [r for r in rows if r["source"] == spec["source"] and r["label"] in spec["labels"]
                and r["path"] not in dropped and r["sid"]]
        groups = defaultdict(set)
        for r in kept:
            groups[r["label"]].add(v2["person_group"][person_key(r)])
        n = len(set().union(*groups.values()))
        per_task[task] = {"files_after_dedup": len(kept), "persons_per_class": {k: len(v) for k, v in sorted(groups.items())},
                          "persons_total": n, "expected": EXPECTED_PERSONS[task], "matches_expected": n == EXPECTED_PERSONS[task]}
        print(f"  {task}: {per_task[task]}")
    out["per_task"] = per_task
    out["example_ids"] = [(r["path"].split("\\")[-1], r["sid"]) for r in rows[:: max(1, len(rows) // 12)]]
    save_ckpt("v3_ids", out)
    return out


if __name__ == "__main__":
    v2 = load_ckpt("v2_duplicates") or run_v2()
    if load_ckpt("v3_ids") is None:
        run_v3(v2)
    else:
        print("v3 checkpoint exists, skipping")
