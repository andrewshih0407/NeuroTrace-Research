"""
NeuroTrace Round 9, PART V9: EXTERNAL validation on the Italian Parkinson's Voice and Speech dataset (Dimauro et
al., IEEE DataPort, CC BY 4.0). Rules written 2026-11-30 BEFORE any model output on this dataset existed. The
only things looked at beforehand were file names, sample rates, file hashes and the demographic sheets.
Nothing below is changed after seeing results; every result is reported. Outputs results/round9_external_*,
checkpoints/round9; nothing earlier is overwritten.

DATA FACTS FOUND BEFORE RUNNING (and how each is handled, fixed now):
  * Groups: 28 PD folders, 22 elderly healthy (EHC), 15 young healthy (YHC). Young controls (age ~20) are not an
    age-matched comparison for PD (age ~67): PRIMARY uses PD vs EHC only; YHC appear only in a secondary line.
  * Person identity: three PD names (Roberto R, Nicola S, Vito S) appear in two or three PD sub-folders with
    matching ages, once at 44.1 kHz and once at 16 kHz -> treated as ONE person each (person id = group + folder
    name), giving 24 PD persons. Folder names are used only as ids.
  * Recording device confound: every 44.1 kHz file is PD (folders 1-5, 6-10); every control is 16 kHz.
    PRIMARY therefore uses 16 kHz-native files only, so sampling rate / device cannot separate the classes.
    The all-files analysis is a secondary line, labelled as device-confounded.
  * One duplicated file (Giulia P: B1 and B2 byte-identical): only one copy is used.
  * Reading text = B1 + B2 ("Il ramarro della zia"); sustained /a/ = VA1 + VA2. No initial-seconds skip (the
    33 s ReadText skip was specific to KCL instructions); same 30 dB trim and 1 s windows as Rounds 7-8.

ANALYSES (all person level; person score = mean of the person's recording probabilities):
  E1 PRIMARY. Frozen-model external test: the Round 8 PRIMARY pipeline (recording-mean wav2vec2-base layer-6
     embedding + StandardScaler + LR) trained on ALL KCL ReadText persons (English; C chosen by inner
     GroupKFold(3) on KCL only, same grid {0.001, 0.01, 0.1, 1}), applied unchanged to Italian reading,
     PD vs EHC, 16 kHz-native files. Threshold 0.5 (from training, never tuned on Italian data).
     Reported: AUC (person bootstrap CI), accuracy (Clopper-Pearson CI), sensitivity, specificity.
  E2 Method replication on the independent Italian cohort: the identical pipeline trained and tested INSIDE
     the Italian data with StratifiedGroupKFold(5) x 3 (seeds 42-44) by person, inner GroupKFold(3) for C.
     This tests the method, not the KCL model. PD vs EHC, 16 kHz-native reading.
  E3 Stopwatch baseline (confound check): PD read more slowly. Same CV as E2 with ONE feature, the trimmed
     reading duration per recording (person score = mean). A model is only interesting if it adds to this.
  E4 Sustained /a/: (a) frozen Round 8 Figshare-/a/ PRIMARY trained on all Figshare /a/ persons, applied to
     Italian VA1/VA2 (PD vs EHC, 16 kHz-native); (b) E2-style internal CV on Italian /a/.
  SECONDARY lines: E1 and E2 with all files (device-confounded); E1 with young controls added.
USAGE  python r9_external.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_voice as V  # noqa: E402
from common import CKPT, RESULTS, SEEDS  # noqa: E402
from cv_metrics import metrics, strip_private  # noqa: E402
from r7_common import SSL_MODELS, json_default  # noqa: E402
from r7_features import rec_key, windows  # noqa: E402
from r7_ssl import SSL_DIR, embed_model  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "italian_pvs"
R9 = CKPT / "round9"
R9.mkdir(parents=True, exist_ok=True)
SUMMARY = RESULTS / "round9_external_summary.txt"
METRICS = RESULTS / "round9_external_metrics.json"
GROUPS = {"28 People with Parkinson's disease": ("PD", "PD"), "22 Elderly Healthy Control": ("EHC", "HC"),
          "15 Young Healthy Control": ("YHC", "HC")}
CLASSES = np.array(["HC", "PD"])
TASK_CODES = {"reading": ("B1", "B2"), "vowel_a": ("VA1", "VA2")}


# ------------------------------------------------------------------ inventory ---
def file_code(name: str) -> str | None:
    up = name.upper()
    for codes in TASK_CODES.values():
        for c in codes:
            if up.startswith(c) and not up[len(c)].isdigit():
                return c
    return None


def inventory() -> list[dict]:
    import soundfile as sf
    rows, seen = [], set()
    for folder, (grp, label) in GROUPS.items():
        for f in sorted((DATA / folder).rglob("*.wav")):
            code = file_code(f.name)
            if code is None:
                continue
            task = next(t for t, cs in TASK_CODES.items() if code in cs)
            person = f"{grp}:{f.parent.name.strip()}"
            h = hashlib.md5(f.read_bytes()).hexdigest()
            if (person, h) in seen:
                continue                                   # byte-identical duplicate inside one person
            seen.add((person, h))
            rows.append({"path": str(f), "task": task, "code": code, "person": person, "group": grp,
                         "label": label, "sr": int(sf.info(str(f)).samplerate)})
    return rows


def ensure_embeddings(paths: list[str]) -> None:
    todo = [p for p in paths if not (SSL_DIR / f"w2v_{rec_key(p)}.npz").exists()]
    if todo:
        embed_model("w2v", SSL_MODELS["w2v"], todo)


def rec_vector(path: str) -> np.ndarray | None:
    z = np.load(SSL_DIR / f"w2v_{rec_key(path)}.npz")
    return z["mid"].mean(axis=0) if int(z["n"]) > 0 else None


def trimmed_duration(path: str) -> float:
    wins, _sr = windows(path)
    return float(len(wins))                                   # whole 1 s windows after the 30 dB trim


# ------------------------------------------------------------------ models ---
def kcl_training(task: str):
    d = V.load_task(task)
    recs, X = V.rec_matrix(d, "w2v_mid")
    return X, d["labels"][recs], d["groups"][recs], d["classes"]


def fit_frozen(X, y, g, classes):
    C, scores = V.inner_C("w2v_mid", X, y, g, classes)
    return V.make("w2v_mid", C).fit(X, y), C, scores


def person_eval(persons, labels, p_pd):
    subs = np.unique(persons)
    ys = np.array([labels[persons == s][0] for s in subs])
    ps = np.array([p_pd[persons == s].mean() for s in subs])
    P = np.column_stack([1 - ps, ps])
    return metrics(ys, P, subs, CLASSES), subs, ys, ps


def internal_cv(X, y, g, fset="w2v_mid"):
    from sklearn.model_selection import StratifiedGroupKFold
    reps = []
    for seed in SEEDS:
        P = np.full(len(y), np.nan)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
            assert not set(g[tr]) & set(g[te]), "person leak"
            C, _ = V.inner_C(fset, X[tr], y[tr], g[tr], CLASSES)
            P[te] = V.fit_proba(fset, C, X[tr], y[tr], X[te], CLASSES)[:, 1]
        reps.append(P)
    return np.mean(reps, axis=0)


def select(rows, task, groups, native_only):
    return [r for r in rows if r["task"] == task and r["group"] in groups and (r["sr"] == 16000 or not native_only)]


def arrays(rows):
    X, keep = [], []
    for r in rows:
        v = rec_vector(r["path"])
        if v is not None:
            X.append(v)
            keep.append(r)
    return (np.vstack(X), np.array([r["label"] for r in keep]), np.array([r["person"] for r in keep]), keep)


def fmt(m):
    a, ci = m["accuracy"], m["accuracy_ci_clopper_pearson"]
    au, aci = m["auc"], m.get("auc_ci", [np.nan, np.nan])
    pb = m["persons_by_class"]
    return (f"persons {m['n_persons']} (PD {pb.get('PD', 0)}, HC {pb.get('HC', 0)}): AUC {au:.3f} [{aci[0]:.3f}, "
            f"{aci[1]:.3f}], acc {a:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] ({m['correct']}), sens {m['sensitivity']:.3f}, "
            f"spec {m['specificity']:.3f}, floor {m['majority_floor']:.3f}")


# ------------------------------------------------------------------ main ---
def main() -> None:
    warnings.filterwarnings("ignore")
    for p in (SUMMARY, METRICS):
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    rows = inventory()
    ensure_embeddings([r["path"] for r in rows])
    res, L = {}, []
    Xk, yk, gk, ck = kcl_training("text_pd_vs_hc")
    model, C, sc = fit_frozen(Xk, yk, gk, ck)
    res["E1_frozen_model"] = {"trained_on": "KCL ReadText, all persons", "C": C, "inner_scores": sc,
                              "kcl_persons": int(len(np.unique(gk)))}

    def frozen(mdl, rows_sel, name):
        X, y, g, _k = arrays(rows_sel)
        p = mdl.predict_proba(X)[:, list(mdl.classes_).index("PD")]
        m, subs, ys, ps = person_eval(g, y, p)
        res[name] = {**m, "_probs": {"persons": subs, "labels": ys, "p": ps}}
        return m
    m = frozen(model, select(rows, "reading", {"PD", "EHC"}, True), "E1_primary_reading_PD_vs_EHC_16k")
    L.append(f"E1 PRIMARY frozen KCL model -> Italian reading, PD vs EHC, 16 kHz-native: {fmt(m)}")
    m = frozen(model, select(rows, "reading", {"PD", "EHC"}, False), "E1s_all_files_device_confounded")
    L.append(f"  secondary, all files (device-confounded): {fmt(m)}")
    m = frozen(model, select(rows, "reading", {"PD", "EHC", "YHC"}, True), "E1s_with_young_controls_16k")
    L.append(f"  secondary, + young controls (age-confounded), 16 kHz: {fmt(m)}")
    X, y, g, kept = arrays(select(rows, "reading", {"PD", "EHC"}, True))
    p = internal_cv(X, y, g)
    m, subs, ys, ps = person_eval(g, y, p)
    res["E2_internal_cv_reading_16k"] = {**m, "_probs": {"persons": subs, "labels": ys, "p": ps}}
    L.append(f"E2 method replication, Italian internal person-split CV (5x3), reading, PD vs EHC, 16 kHz: {fmt(m)}")
    dur = np.array([[trimmed_duration(r["path"])] for r in kept])
    p = internal_cv(dur, y, g, fset="VC")
    m, subs, ys, ps = person_eval(g, y, p)
    res["E3_stopwatch_baseline_reading_16k"] = {**m, "_probs": {"persons": subs, "labels": ys, "p": ps}}
    L.append(f"E3 stopwatch baseline (trimmed reading duration only), same CV: {fmt(m)}")
    Xa, ya, ga, _ = arrays(select(rows, "reading", {"PD", "EHC"}, False))
    p = internal_cv(Xa, ya, ga)
    m, *_ = person_eval(ga, ya, p)
    res["E2s_internal_cv_all_files_device_confounded"] = m
    L.append(f"  secondary E2 with all files (device-confounded): {fmt(m)}")
    Xf, yf, gf, cf = kcl_training("ahh_pd_vs_hc")
    model_a, Ca, _ = fit_frozen(Xf, yf, gf, cf)
    m = frozen(model_a, select(rows, "vowel_a", {"PD", "EHC"}, True), "E4a_frozen_figshare_a_to_italian_a_16k")
    res["E4a_frozen_figshare_a_to_italian_a_16k"]["C"] = Ca
    L.append(f"E4a frozen Figshare /a/ model -> Italian /a/, PD vs EHC, 16 kHz: {fmt(m)}")
    Xv, yv, gv, _ = arrays(select(rows, "vowel_a", {"PD", "EHC"}, True))
    p = internal_cv(Xv, yv, gv)
    m, *_ = person_eval(gv, yv, p)
    res["E4b_internal_cv_italian_a_16k"] = m
    L.append(f"E4b Italian /a/ internal person-split CV (5x3), PD vs EHC, 16 kHz: {fmt(m)}")
    inv = {"files_used": len(rows), "by_group_task_sr": {}}
    for r in rows:
        k = f"{r['group']}|{r['task']}|{r['sr']}"
        inv["by_group_task_sr"][k] = inv["by_group_task_sr"].get(k, 0) + 1
    res["inventory"] = inv
    head = ["NeuroTrace Round 9 - PART V9: external validation on the Italian Parkinson's Voice and Speech dataset",
            "=" * 72, "", "PROVENANCE",
            "Rules fixed before any model output on this dataset: docstring of scripts/r9_external.py. Frozen models",
            "were trained on KCL / Figshare only; the Italian data never influenced any weight, C or threshold in E1",
            "and E4a. Person-level metrics; threshold 0.5. Nothing earlier was overwritten.",
            f"Run on {date.today().isoformat()}. Files used: {inv['files_used']} {inv['by_group_task_sr']}",
            f"E1 frozen model: KCL ReadText, {res['E1_frozen_model']['kcl_persons']} persons, C = {C}.", ""]
    text = "\n".join(head + L) + "\n"
    SUMMARY.write_text(text, encoding="utf-8")
    probs = {k: v["_probs"] for k, v in res.items() if isinstance(v, dict) and "_probs" in v}
    (R9 / "person_probs.json").write_text(json.dumps(probs, default=json_default), encoding="utf-8")
    METRICS.write_text(json.dumps(strip_private(res), indent=1, default=json_default), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
