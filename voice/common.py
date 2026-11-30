"""Shared pieces for NeuroTrace Round 6 PART V (voice).

The feature extractor and speaker-ID parsers are loaded verbatim from
..\\..\\neurotrace_rerun.py (AST extraction), so there is no hand-copied drift.
All fixed analysis constants live here and were set before any model was run.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]          # ...\neurotrace\voice_audit
NEUROTRACE = ROOT.parent                             # ...\neurotrace
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"
for _d in (RESULTS, CKPT):
    _d.mkdir(parents=True, exist_ok=True)

# ---- pre-registered constants (fixed before running) -----------------------
SEEDS = (42, 43, 44)              # repeated StratifiedGroupKFold(5) x 3
N_OUTER = 5
N_INNER = 3                       # inner GroupKFold(3) on the training fold
SVM_GRID = {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.001, 0.01, 0.1]}
INNER_SCORING = "accuracy"        # same tuning criterion as the original notebook
N_BOOT = 2000
BOOT_SEED = 42
THRESHOLD = 0.5                   # binary; four-class uses argmax
AUC_CONFOUND = 0.75               # V6a decision rule
# V2 near-duplicate fingerprint
FP_SR = 8000
FP_NMELS = 64
FP_NFFT = 1024
FP_HOP = 256
FP_TRIM_DB = 30
FP_R = 0.98
FP_MIN_FRAMES = 20                # pairs with fewer aligned frames (<0.64 s) are not scored

FEATURE_NAMES = (["duration", "rms_mean", "rms_std", "zcr_mean", "zcr_std", "f0_mean", "f0_std"]
                 + [f"mfcc{i}_mean" for i in range(13)] + [f"mfcc{i}_std" for i in range(13)])
ABLATION_DROP = ["duration", "rms_mean", "rms_std"]
CONDITION_NAMES = ["duration", "rms_mean", "rms_std", "peak_amplitude", "sample_rate", "noise_floor"]


def _load_functions(src_path: Path, names: list[str]) -> dict:
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    missing = set(names) - {n.name for n in nodes}
    if missing:
        raise RuntimeError(f"functions not found in {src_path}: {missing}")
    module = ast.Module(body=nodes, type_ignores=[])
    import librosa  # noqa: F401  (needed in the exec namespace)
    ns: dict = {"np": np, "re": re, "librosa": librosa, "hashlib": hashlib}
    exec(compile(module, str(src_path), "exec"), ns)  # source is the user's own project file
    return {n: ns[n] for n in names}


_RERUN = _load_functions(NEUROTRACE / "neurotrace_rerun.py",
                         ["extract_features_for_file", "sid_vowel", "sid_ahh", "sid_kcl", "md5"])
extract_features_for_file = _RERUN["extract_features_for_file"]
sid_vowel = _RERUN["sid_vowel"]
sid_ahh = _RERUN["sid_ahh"]
sid_kcl = _RERUN["sid_kcl"]
md5 = _RERUN["md5"]


def load_app_extractor():
    """The extractor actually called by app.py at inference (for the V4 comparison)."""
    return _load_functions(NEUROTRACE / "app.py", ["extract_features"])["extract_features"]


def vowel_label(name: str) -> str | None:
    n = name.upper()
    for k in ("HC", "PSP", "MSA", "PD"):
        if n.startswith(k):
            return k
    return None


def _vowel_letter(name: str) -> str:
    m = re.match(r"^(HC|PD|PSP|MSA)\d+([ai])\d", name, re.I)
    return m.group(2).lower() if m else ""


def _variant(name: str) -> str:
    stem = Path(name).stem
    return stem.split("_", 1)[1] if "_" in stem else "base"


# ---- dataset definitions ----------------------------------------------------
def kcl_root() -> Path | None:
    base = DATA / "kcl"
    if not base.exists():
        return None
    hits = [p for p in base.rglob("ReadText") if p.is_dir()]
    return hits[0].parent if hits else None


def list_recordings() -> list[dict]:
    """Every audio file each task uses (the file sets the notebook globbed)."""
    rows: list[dict] = []
    vow = DATA / "archive12" / "records" / "records"
    for p in sorted(vow.glob("*.wav")):
        lab = vowel_label(p.name)
        if lab:
            rows.append({"path": str(p), "dataset": "figshare_vowels", "label": lab,
                         "sid": sid_vowel(p.name), "vowel": _vowel_letter(p.name),
                         "variant": _variant(p.name), "source": "vowels"})
    for sub, lab in (("HC_AH/HC_AH", "HC"), ("PD_AH/PD_AH", "PD")):
        for p in sorted((DATA / "archive11" / sub).glob("*.wav")):
            rows.append({"path": str(p), "dataset": "ahh_figshare", "label": lab, "sid": sid_ahh(p.name),
                         "vowel": "a", "variant": "base", "source": "ahh"})
    kcl = kcl_root()
    if kcl is not None:
        for part in ("ReadText", "SpontaneousDialogue"):
            for lab in ("HC", "PD"):
                for p in sorted((kcl / part / lab).glob("*.wav")):
                    rows.append({"path": str(p), "dataset": f"kcl_{part}", "label": lab,
                                 "sid": sid_kcl(p.name), "vowel": "", "variant": "base", "source": "text"})
    return rows


TASKS = {
    "fourclass_vowels": {"source": "vowels", "labels": ["HC", "MSA", "PD", "PSP"]},
    "ahh_pd_vs_hc": {"source": "ahh", "labels": ["HC", "PD"]},
    "vowels_pd_vs_hc": {"source": "vowels", "labels": ["HC", "PD"]},
    "text_pd_vs_hc": {"source": "text", "labels": ["HC", "PD"]},
}
EXPECTED_PERSONS = {"fourclass_vowels": 83, "ahh_pd_vs_hc": 81, "vowels_pd_vs_hc": 44, "text_pd_vs_hc": 37}


# ---- checkpoint helpers -----------------------------------------------------
def ckpt_path(name: str) -> Path:
    return CKPT / f"{name}.json"


def load_ckpt(name: str):
    p = ckpt_path(name)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save_ckpt(name: str, obj) -> None:
    tmp = ckpt_path(name).with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=json_default), encoding="utf-8")
    tmp.replace(ckpt_path(name))


def json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
