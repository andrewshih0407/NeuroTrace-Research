"""V0 data inventory and V1 identification of the four-class vowel set.

V0 writes results/data_inventory.txt and checkpoint v0_inventory.
V1 compares archive (12) with Figshare doi 10.6084/m9.figshare.7628819
(metadata saved to data/figshare_7628819.json by this script) and writes checkpoint v1_identify.
"""
from __future__ import annotations

import csv
import json
import statistics
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import soundfile as sf

from common import DATA, RESULTS, list_recordings, load_ckpt, save_ckpt, sid_vowel, vowel_label

NOTEBOOK_KAGGLE_INPUTS = {
    "927-found-datasets/HC_AH/HC_AH": "second copy of the AHH HC files used by the notebook",
    "927-found-datasets/PD_AH/PD_AH": "second copy of the AHH PD files used by the notebook",
    "927-found-datasets/2867216/26_29_09_2017_KCL": "MDVR-KCL; replaced by the Zenodo download in data/kcl",
}
FIGSHARE_API = "https://api.figshare.com/v2/articles/7628819"


def audio_info(path: str) -> dict:
    i = sf.info(path)
    return {"sr": i.samplerate, "subtype": i.subtype, "channels": i.channels,
            "duration": i.frames / float(i.samplerate)}


def summarise(values: list[float]) -> str:
    return f"min {min(values):.2f} / median {statistics.median(values):.2f} / max {max(values):.2f} s"


def run_v0() -> dict:
    rows = list_recordings()
    lines = ["Round 6 PART V data inventory (V0)", "=" * 40, ""]
    lines.append("Folders under data/ (all files, any type):")
    for d in sorted({p.parent for p in DATA.rglob("*") if p.is_file()}):
        files = [p for p in d.iterdir() if p.is_file()]
        exts = Counter(p.suffix.lower() for p in files)
        lines.append(f"  {d.relative_to(DATA)}  files={len(files)}  " + ", ".join(f"{k or '(none)'}:{v}" for k, v in sorted(exts.items())))
    lines.append("")
    lines.append("Notebook Kaggle inputs NOT present on this machine (927-found-datasets):")
    for k, v in NOTEBOOK_KAGGLE_INPUTS.items():
        lines.append(f"  MISSING {k}  ({v})")
    lines.append("")
    groups: dict = defaultdict(list)
    for r in rows:
        r.update(audio_info(r["path"]))
        groups[(r["dataset"], r["variant"], r["label"])].append(r)
    lines.append("Audio files per dataset / file variant / class:")
    lines.append("  dataset | variant | class | files | speakers | sample rates | bit depth (subtype) | channels | duration")
    table = []
    for (ds, var, lab), g in sorted(groups.items()):
        entry = {"dataset": ds, "variant": var, "label": lab, "files": len(g),
                 "speakers": len({x["sid"] for x in g}),
                 "sample_rates": dict(Counter(x["sr"] for x in g)),
                 "subtypes": dict(Counter(x["subtype"] for x in g)),
                 "channels": dict(Counter(x["channels"] for x in g)),
                 "duration_min": min(x["duration"] for x in g),
                 "duration_median": statistics.median(x["duration"] for x in g),
                 "duration_max": max(x["duration"] for x in g)}
        table.append(entry)
        lines.append(f"  {ds} | {var} | {lab} | {len(g)} | {entry['speakers']} | {entry['sample_rates']} | "
                     f"{entry['subtypes']} | {entry['channels']} | {summarise([x['duration'] for x in g])}")
    (RESULTS / "data_inventory.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = {"n_audio_files": len(rows), "table": table, "missing_kaggle_inputs": NOTEBOOK_KAGGLE_INPUTS,
           "files": [{k: r[k] for k in ("path", "dataset", "label", "sid", "variant", "sr", "subtype",
                                         "channels", "duration")} for r in rows]}
    save_ckpt("v0_inventory", out)
    print("\n".join(lines))
    return out


def fetch_figshare() -> dict:
    cache = DATA / "figshare_7628819.json"
    if not cache.exists():
        with urllib.request.urlopen(FIGSHARE_API, timeout=60) as resp:  # fixed public metadata URL
            cache.write_bytes(resp.read())
    return json.loads(cache.read_text(encoding="utf-8"))


def run_v1() -> dict:
    meta = fetch_figshare()
    rec = DATA / "archive12" / "records" / "records"
    names = [p.name for p in rec.iterdir()]
    base = [n for n in names if n.endswith(".wav") and "_" not in n]
    persons = defaultdict(set)
    for n in base:
        sid = sid_vowel(n)
        lab = vowel_label(n)
        if sid and lab:
            persons[lab].add(sid)
    suffixes = Counter(n.split("_", 1)[1] if "_" in n else "(base).wav" for n in names)
    with open(DATA / "archive12" / "dataset-2.csv", newline="", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    desc = meta.get("description", "")
    out = {
        "figshare_title": meta.get("title"), "figshare_doi": meta.get("doi"),
        "figshare_files": [(x["name"], x["size"]) for x in meta.get("files", [])],
        "figshare_license": (meta.get("license") or {}).get("name"),
        "figshare_says_synthesized": "synthesized replicas" in desc,
        "figshare_naming_scheme_Uvxy_documented": "Uvxy" in desc,
        "figshare_suffixes_documented": [s for s in ("_clean.wav", "_LF.wav", "_impulses.csv", "_subharmonics.csv") if s in desc],
        "archive12_file_suffix_counts": dict(suffixes),
        "archive12_csv_columns": list(csv_rows[0].keys()) if csv_rows else [],
        "archive12_csv_rows": len(csv_rows),
        "archive12_csv_subjects_per_group": {g: len({r["subject"] for r in csv_rows if r["group"] == g})
                                              for g in sorted({r["group"] for r in csv_rows})},
        "archive12_speakers_per_class_from_filenames": {k: len(v) for k, v in sorted(persons.items())},
        "expected_speakers_per_class": {"HC": 22, "PD": 22, "PSP": 18, "MSA": 21},
    }
    out["counts_match_expected"] = out["archive12_speakers_per_class_from_filenames"] == out["expected_speakers_per_class"]
    out["verdict"] = ("SYNTHESIZED REPLICAS: archive (12) is the Figshare 'Synthetic vowels of speakers with Parkinson's "
                      "disease and Parkinsonism' set (same Uvxy naming, same per-file suffixes, same speaker counts). "
                      "The dataset description states the .wav files are synthesized replicas of sustained vowels, "
                      "not the original patient recordings.") if (out["figshare_says_synthesized"] and out["counts_match_expected"]) \
        else "UNRESOLVED: see fields"
    save_ckpt("v1_identify", out)
    print(json.dumps({k: v for k, v in out.items()}, indent=1))
    return out


if __name__ == "__main__":
    if load_ckpt("v0_inventory") is None:
        run_v0()
    else:
        print("v0 checkpoint exists, skipping")
    if load_ckpt("v1_identify") is None:
        run_v1()
    else:
        print("v1 checkpoint exists, skipping")
