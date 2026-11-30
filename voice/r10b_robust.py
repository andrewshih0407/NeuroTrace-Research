"""
NeuroTrace Round 10b: a voice model built to ignore recording conditions. Rules written 2026-11-30, BEFORE any
Round 10b number existed. Nothing below changes after seeing results; every number is reported. Outputs
results/round10b_robust_*; caches checkpoints/round10; nothing earlier is overwritten.

WHY: Round 9b showed that the Round 8 KCL reading model scores Italian recordings above chance from their
SILENT parts alone (AUC 0.706), i.e. it partly reads the microphone/room. Round 10b removes the two obvious
carriers of recording conditions from the INPUT before the model ever sees it, and then checks whether the
model still works and whether it still reacts to silence.

ROBUST INPUT (fixed now): load the file at its native rate (mono); KCL ReadText: drop the first 33 s as in every
earlier round; keep ONLY the samples inside librosa.effects.split(y, top_db=30) (speech-only, exactly the
Round 9b Test 1b definition); band-pass 300-3400 Hz (4th-order Butterworth, zero-phase sosfiltfilt; the
telephone band, which removes mains hum, low-frequency room noise and high-frequency microphone differences);
then the unchanged Round 8 embedding path (1 s windows, resample to 16 kHz, wav2vec2-base layer 6, mean over
windows = one 768-d vector per recording). wav2vec2's feature extractor already normalises each window to zero
mean / unit variance, so loudness is not a separate step. Recordings with < 1 full window are dropped (reported).
SILENCE-ONLY INPUT (the control): the samples OUTSIDE the same split, same band-pass, same embedding.

MODEL: identical to Round 8 PRIMARY: StandardScaler + LogisticRegression, C in {0.001, 0.01, 0.1, 1} chosen by
inner GroupKFold(3) by person; person score = mean recording probability; threshold 0.5.

ANALYSES
  R1 (primary) KCL ReadText, Round 8 outer folds (StratifiedGroupKFold(5) x 3, seeds 42-44, same person folds):
     person-level metrics of the robust model; paired person-bootstrap (2000, rng 2026) CI of the AUC
     difference robust minus Round 8 PRIMARY on the same persons.
  R2 (primary control) KCL condition reliance: in every outer fold, the robust model fitted on the training
     persons scores the SILENCE-ONLY vectors of the test persons. Person AUC (mean over repeats), bootstrap CI,
     one-sided Mann-Whitney p. The same is done for the Round 8 PRIMARY pipeline (its own trimmed full-signal
     training input, no band-pass; silence-only test input without band-pass, as Round 9b) for comparison.
  R3 (EXPLORATORY, NOT an independent external test: the Italian data were seen in Round 9/9b) the robust model
     fitted on all KCL ReadText persons, applied frozen to Italian reading (B1+B2, PD vs elderly controls,
     16 kHz-native, same persons as Round 9 E1): AUC on the robust (speech) input and on the silence-only input.

PRE-STATED READING (one line each)
  R1: report AUC and the difference CI; "keeps performance" if the difference CI includes 0 or is above 0,
      "loses performance" if its upper bound < 0.
  R2: "no condition reliance shown in KCL" if the robust model's silence-only AUC CI includes 0.5;
      "still reacts to conditions" if its lower bound > 0.5; "inverted" if the upper bound < 0.5.
  R3: numbers only, labelled exploratory. A real external claim needs an unseen cohort (ROUND10_NEUROVOZ_PROTOCOL).
USAGE  python r10b_robust.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_voice as V  # noqa: E402
import r9_external as R  # noqa: E402
from common import CKPT, RESULTS, SEEDS  # noqa: E402
from cv_metrics import metrics, strip_private  # noqa: E402
from r7_common import READTEXT_SKIP_S, json_default  # noqa: E402
from r7_features import rec_key  # noqa: E402
from r9b_check import Embedder, boot_ci, mw_p  # noqa: E402

R10 = CKPT / "round10"
R10.mkdir(parents=True, exist_ok=True)
SUMMARY = RESULTS / "round10b_robust_summary.txt"
METRICS = RESULTS / "round10b_robust_metrics.json"
BAND = (300.0, 3400.0)
N_BOOT = 2000


# ------------------------------------------------------------------ input ---
def load_parts(path: str):
    import librosa
    y, sr = librosa.load(path, sr=None, mono=True)
    if "ReadText" in path.replace("\\", "/"):
        y = y[min(len(y), int(READTEXT_SKIP_S * sr)):]
    speech = np.zeros(len(y), bool)
    for a, b in librosa.effects.split(y, top_db=30):
        speech[a:b] = True
    return y[speech], y[~speech], sr


def bandpass(y, sr):
    from scipy.signal import butter, sosfiltfilt
    if len(y) < 64:
        return y
    sos = butter(4, [BAND[0], min(BAND[1], 0.45 * sr)], btype="band", fs=sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def vector(emb: Embedder, path: str, kind: str):
    """kind: robust (speech, band-passed) | silence_bp (silence, band-passed) | silence_raw (silence, no filter)."""
    f = R10 / f"{kind}_{rec_key(path)}.npy"
    if f.exists():
        v = np.load(f)
        return None if v.size == 0 else v
    speech, silence, sr = load_parts(path)
    sig = {"robust": lambda: bandpass(speech, sr), "silence_bp": lambda: bandpass(silence, sr),
           "silence_raw": lambda: silence}[kind]()
    wins = emb.windows16(sig, sr)
    v = emb.window_embeddings(wins).mean(axis=0) if wins else np.zeros(0, np.float32)
    np.save(f, v)
    return None if v.size == 0 else v


# ------------------------------------------------------------------ helpers ---
def person_auc_block(persons, labels, p):
    subs = np.unique(persons)
    y = np.array([int(labels[persons == s][0] == "PD") for s in subs])
    ps = np.array([p[persons == s].mean() for s in subs])
    from sklearn.metrics import roc_auc_score
    return {"auc": float(roc_auc_score(y, ps)), "auc_ci": boot_ci(y, ps), "p_one_sided": mw_p(y, ps),
            "n_pd": int(y.sum()), "n_hc": int((1 - y).sum())}, subs, y, ps


def verdict_ci(ci, inside, above, below):
    return above if ci[0] > 0.5 else below if ci[1] < 0.5 else inside


def paired_diff_ci(y, pa, pb, seed=2026):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    vals = []
    while len(vals) < N_BOOT:
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            vals.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    return float(roc_auc_score(y, pa) - roc_auc_score(y, pb)), [float(np.percentile(vals, 2.5)),
                                                              float(np.percentile(vals, 97.5))]


def kcl_matrices(emb, d):
    """Recording-index-aligned matrices; rows kept = recordings in Round 8 AND with all three inputs."""
    recs8, X8 = V.rec_matrix(d, "w2v_mid")
    rows, mats = [], {"robust": [], "silence_bp": [], "silence_raw": [], "r8": []}
    dropped = []
    for j, i in enumerate(recs8):
        vs = {k: vector(emb, d["paths"][i], k) for k in ("robust", "silence_bp", "silence_raw")}
        if any(v is None for v in vs.values()):
            dropped.append(str(d["groups"][i]))
            continue
        rows.append(i)
        for k, v in vs.items():
            mats[k].append(v)
        mats["r8"].append(X8[j])
    return np.array(rows), {k: np.vstack(v).astype(np.float64) for k, v in mats.items()}, dropped


# ------------------------------------------------------------------ R1 / R2 ---
def kcl_cv(d, rows, M):
    y, g, classes = d["labels"][rows], d["groups"][rows], d["classes"]
    out = {k: [] for k in ("robust", "robust_on_silence", "r8", "r8_on_silence")}
    for seed in SEEDS:
        P = {k: np.full(len(rows), np.nan) for k in out}
        for _trw, _tew, te_rec in V.outer_folds(d, seed):
            te = np.isin(rows, te_rec)
            tr = ~te
            assert not set(g[tr]) & set(g[te]), "person leak"
            for name, train_key, sil_key in (("robust", "robust", "silence_bp"), ("r8", "r8", "silence_raw")):
                C, _ = V.inner_C("w2v_mid", M[train_key][tr], y[tr], g[tr], classes)
                m = V.make("w2v_mid", C).fit(M[train_key][tr], y[tr])
                pos = list(m.classes_).index(classes[1])
                P[name][te] = m.predict_proba(M[train_key][te])[:, pos]
                P[f"{name}_on_silence"][te] = m.predict_proba(M[sil_key][te])[:, pos]
        for k in out:
            assert not np.isnan(P[k]).any()
            out[k].append(P[k])
    return {k: np.mean(v, axis=0) for k, v in out.items()}, y, g


# ------------------------------------------------------------------ R3 ---
def italian(emb, d, rows, M):
    y, g, classes = d["labels"][rows], d["groups"][rows], d["classes"]
    C, scores = V.inner_C("w2v_mid", M["robust"], y, g, classes)
    m = V.make("w2v_mid", C).fit(M["robust"], y)
    pos = list(m.classes_).index(classes[1])
    it = R.select(R.inventory(), "reading", ("PD", "EHC"), native_only=True)
    res, dropped = {"C": C, "inner_scores": scores}, []
    for kind in ("robust", "silence_bp"):
        keep, X = [], []
        for r in it:
            v = vector(emb, r["path"], kind)
            if v is None:
                dropped.append((kind, r["person"]))
                continue
            keep.append(r)
            X.append(v)
        p = m.predict_proba(np.vstack(X).astype(np.float64))[:, pos]
        blk, *_ = person_auc_block(np.array([r["person"] for r in keep]), np.array([r["label"] for r in keep]), p)
        res[kind] = blk
    res["dropped_recordings"] = dropped
    return res


def fmt(b):
    return (f"AUC {b['auc']:.3f} [{b['auc_ci'][0]:.3f}, {b['auc_ci'][1]:.3f}], one-sided p {b['p_one_sided']:.4f}, "
            f"n = {b['n_pd']} PD / {b['n_hc']} HC")


def main():
    warnings.filterwarnings("ignore")
    for f in (SUMMARY, METRICS):
        if f.exists():
            raise SystemExit(f"refusing to overwrite {f}")
    emb = Embedder()
    d = V.load_task("text_pd_vs_hc")
    rows, M, dropped = kcl_matrices(emb, d)
    P, y, g = kcl_cv(d, rows, M)
    res = {"kcl_recordings_used": int(len(rows)), "kcl_dropped_persons": dropped}
    persons = {}
    for k, p in P.items():
        blk, subs, ys, ps = person_auc_block(g, y, p)
        res[f"R{'1' if k in ('robust', 'r8') else '2'}_{k}"] = blk
        persons[k] = (subs, ys, ps)
    full = metrics(np.where(persons["robust"][1] == 1, "PD", "HC"),
                   np.column_stack([1 - persons["robust"][2], persons["robust"][2]]), persons["robust"][0],
                   np.array(["HC", "PD"]))
    res["R1_robust_full_metrics"] = strip_private(full)
    diff, ci = paired_diff_ci(persons["robust"][1], persons["robust"][2], persons["r8"][2])
    res["R1_auc_diff_robust_minus_r8"] = {"diff": diff, "ci": ci}
    res["R3_italian_exploratory"] = italian(emb, d, rows, M)
    v1 = "keeps performance" if ci[1] >= 0 else "loses performance"
    v2 = verdict_ci(res["R2_robust_on_silence"]["auc_ci"], "no condition reliance shown in KCL",
                    "still reacts to conditions", "inverted")
    res["verdicts"] = {"R1": v1, "R2": v2}
    acc = full["accuracy"]
    lines = [
        "NeuroTrace Round 10b: condition-robust voice model (rules in r10b_robust.py docstring)", "",
        f"KCL ReadText recordings used: {len(rows)}; persons dropped (no full window of speech or silence): "
        f"{dropped or 'none'}", "",
        "R1  KCL 5x3 person-split CV",
        f"  Round 8 PRIMARY (same persons): {fmt(res['R1_r8'])}",
        f"  Robust model:                   {fmt(res['R1_robust'])}",
        f"  Robust model accuracy {acc:.3f}, sens {full['sensitivity']:.3f}, spec {full['specificity']:.3f}",
        f"  AUC difference robust - R8: {diff:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]  ->  {v1}", "",
        "R2  KCL condition reliance (fold models fed silence-only input of test persons)",
        f"  Round 8 PRIMARY on silence: {fmt(res['R2_r8_on_silence'])}",
        f"  Robust model on silence:    {fmt(res['R2_robust_on_silence'])}  ->  {v2}", "",
        "R3  EXPLORATORY (Italian data already seen in Round 9/9b; not an independent external test)",
        f"  frozen robust model, Italian speech input:  {fmt(res['R3_italian_exploratory']['robust'])}",
        f"  frozen robust model, Italian silence input: {fmt(res['R3_italian_exploratory']['silence_bp'])}",
        f"  (Round 9 E1 frozen R8 model: speech 0.759, silence-only 0.706)",
    ]
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    METRICS.write_text(json.dumps(res, indent=1, default=json_default), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
