"""Round 7 V7: 1.0 s windows and per-window V-A / V-B / V-C features (see r7_common.py docstring).

One .npz per recording in checkpoints/round7/features/hand/ (resumable). Run:  python r7_features.py
"""
from __future__ import annotations

import ast
import csv
import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np

SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from common import DATA, NEUROTRACE, TASKS, list_recordings, load_ckpt  # noqa: E402
from r7_common import (FEATURE_DIR, FUSION_TASK, PRIMARY_TASKS, READTEXT_SKIP_S, TRIM_DB,  # noqa: E402
                       VB_PRAAT_NAMES, VOWEL_TASKS, WIN_S)
from v2_v3_dups_ids import person_key  # noqa: E402

HAND_DIR = FEATURE_DIR / "hand"
HAND_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = 4


# ---- task membership ----------------------------------------------------------
def task_recordings(task: str) -> dict:
    """Paths, labels and person groups of one task: the Round 6 file set (or all dialogue files)."""
    v2, v4 = load_ckpt("v2_duplicates"), load_ckpt("v4_features")
    dropped = set(v2["files_dropped_as_duplicates"])
    if task == FUSION_TASK:
        spec = {"labels": ["HC", "PD"]}
        keep = lambda r: r["dataset"] == "kcl_SpontaneousDialogue"  # noqa: E731
    else:
        spec = TASKS[task]
        keep = lambda r: (r["source"] == spec["source"] and r["path"] not in dropped  # noqa: E731
                          and v4["rows"][r["path"]]["features"] is not None)
    rows = [r for r in list_recordings() if keep(r) and r["label"] in spec["labels"]]
    return {"paths": [r["path"] for r in rows], "labels": np.array([r["label"] for r in rows]),
            "groups": np.array([v2["person_group"][person_key(r)] for r in rows]),
            "classes": np.array(spec["labels"]), "datasets": [r["dataset"] for r in rows]}


def all_paths() -> list[str]:
    seen: dict[str, None] = {}
    for t in PRIMARY_TASKS + (FUSION_TASK,):
        for p in task_recordings(t)["paths"]:
            seen.setdefault(p, None)
    return list(seen)


def rec_key(path: str) -> str:
    return hashlib.sha1(path.encode("utf-8")).hexdigest()[:16]


# ---- windows ------------------------------------------------------------------
def windows(path: str) -> tuple[list[np.ndarray], int]:
    import librosa
    y, sr = librosa.load(path, sr=None, mono=True)
    if "ReadText" in path.replace("\\", "/"):
        y = y[min(len(y), int(READTEXT_SKIP_S * sr)):]
    if len(y) == 0:
        return [], sr
    y, _ = librosa.effects.trim(y, top_db=TRIM_DB)
    n = int(round(WIN_S * sr))
    return [y[i * n:(i + 1) * n] for i in range(len(y) // n)], sr


# ---- V-A: the training extractor, served a window instead of a file -------------
class _LibrosaShim:
    def __init__(self):
        import librosa
        self._real = librosa
        self.current: tuple[np.ndarray, int] | None = None

    def load(self, *_a, **_k):
        return self.current

    def __getattr__(self, name):
        return getattr(self._real, name)


_VA = {}


def va_features(win: np.ndarray, sr: int) -> list[float]:
    if not _VA:
        src = (NEUROTRACE / "neurotrace_rerun.py").read_text(encoding="utf-8")
        node = next(n for n in ast.parse(src).body
                    if isinstance(n, ast.FunctionDef) and n.name == "extract_features_for_file")
        shim = _LibrosaShim()
        ns = {"np": np, "librosa": shim}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "neurotrace_rerun.py", "exec"), ns)
        _VA.update(fn=ns["extract_features_for_file"], shim=shim)
    _VA["shim"].current = (win.astype(np.float32), sr)
    out = _VA["fn"]("window.wav")            # neutral name: no ReadText trimming inside a window
    return [float(v) for v in out]


# ---- V-B: Praat ---------------------------------------------------------------
def _nan(v) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return v if np.isfinite(v) else float("nan")


def vb_features(win: np.ndarray, sr: int) -> list[float]:
    import parselmouth
    from parselmouth.praat import call
    snd = parselmouth.Sound(win.astype(np.float64), sampling_frequency=sr)
    out = dict.fromkeys(VB_PRAAT_NAMES, float("nan"))
    try:
        pitch = call(snd, "To Pitch (cc)", 0, 75, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 500)
        f0 = pitch.selected_array["frequency"]
        f0 = f0[f0 > 0]
        if len(f0):
            out["f0_mean"], out["f0_sd"] = float(f0.mean()), float(f0.std(ddof=1)) if len(f0) > 1 else float("nan")
        pp = call(snd, "To PointProcess (periodic, cc)", 75, 500)
        out["jitter_local"] = _nan(call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
        out["jitter_rap"] = _nan(call(pp, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3))
        out["jitter_ppq5"] = _nan(call(pp, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3))
        out["shimmer_local"] = _nan(call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
        out["shimmer_apq3"] = _nan(call([snd, pp], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
        out["shimmer_apq11"] = _nan(call([snd, pp], "Get shimmer (apq11)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    except parselmouth.PraatError:
        pass
    try:
        harm = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
        out["hnr"] = _nan(call(harm, "Get mean", 0, 0))
    except parselmouth.PraatError:
        pass
    try:
        cep = call(snd, "To PowerCepstrogram", 60, 0.002, 5000, 50)
        out["cpps"] = _nan(call(cep, "Get CPPS", "yes", 0.02, 0.0005, 60, 330, 0.05, "Parabolic", 0.001, 0.05,
                                "Exponential decay", "Robust"))
    except parselmouth.PraatError:
        pass
    try:
        fm = call(snd, "To Formant (burg)", 0, 5, 5500, 0.025, 50)
        for k in (1, 2, 3):
            out[f"f{k}_mean"] = _nan(call(fm, "Get mean", k, 0, 0, "hertz"))
    except parselmouth.PraatError:
        pass
    return [out[n] for n in VB_PRAAT_NAMES]


# ---- V-C: eGeMAPS ---------------------------------------------------------------
_SMILE = {}


def vc_features(win: np.ndarray, sr: int) -> tuple[list[float], list[str]]:
    if not _SMILE:
        import opensmile
        _SMILE["s"] = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                      feature_level=opensmile.FeatureLevel.Functionals)
    df = _SMILE["s"].process_signal(win.astype(np.float32), sr)
    return [float(v) for v in df.iloc[0].to_numpy()], list(df.columns)


# ---- worker -----------------------------------------------------------------------
def work(path: str) -> str:
    warnings.filterwarnings("ignore")
    out = HAND_DIR / f"{rec_key(path)}.npz"
    if out.exists():
        return "cached"
    wins, sr = windows(path)
    va, vb, vc, names = [], [], [], []
    for w in wins:
        va.append(va_features(w, sr))
        vb.append(vb_features(w, sr))
        f, names = vc_features(w, sr)
        vc.append(f)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, VA=np.asarray(va, float).reshape(len(wins), -1),
                        VB=np.asarray(vb, float).reshape(len(wins), -1),
                        VC=np.asarray(vc, float).reshape(len(wins), -1),
                        vc_names=np.array(names), sr=sr, n=len(wins), path=path)
    tmp.replace(out)
    return f"{len(wins)} windows"


def _worker():
    import r7_features
    return r7_features.work


def dataset_columns() -> dict[str, list[float]]:
    """dataset-2.csv jitter/shimmer/HNR/SHR by record (vowel tasks only)."""
    with open(DATA / "archive12" / "dataset-2.csv", encoding="utf-8") as fh:
        return {r["record"]: [float(r["jitter"]), float(r["shimmer"]), float(r["HNR"]), float(r["SHR"])]
                for r in csv.DictReader(fh)}


def main() -> None:
    from joblib import Parallel, delayed
    paths = all_paths()
    todo = [p for p in paths if not (HAND_DIR / f"{rec_key(p)}.npz").exists()]
    print(f"V7 features: {len(paths)} recordings, {len(paths) - len(todo)} cached, {len(todo)} to do", flush=True)
    step = 24
    for s in range(0, len(todo), step):
        Parallel(n_jobs=N_JOBS)(delayed(_worker())(p) for p in todo[s:s + step])
        print(f"  {min(s + step, len(todo))}/{len(todo)} recordings done", flush=True)
    print("V7 features done", flush=True)


if __name__ == "__main__":
    main()
