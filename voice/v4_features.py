"""V4: 33 features (extract_features_for_file from neurotrace_rerun.py, unchanged) plus the
V6a recording-condition features, for every audio file. Resumable: features are saved in chunks
to checkpoints/v4_features.json. Then the 5-file verification against the deployed models.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import librosa
import numpy as np
from joblib import Parallel, delayed

from common import (CONDITION_NAMES, FEATURE_NAMES, NEUROTRACE, extract_features_for_file, list_recordings,
                    load_app_extractor, load_ckpt, save_ckpt)

CHUNK = 48
SCRIPTS_DIR = str(Path(__file__).resolve().parent)


def _worker():
    """Return work() from the importable module, not __main__, so loky pickles it by reference."""
    import v4_features
    return v4_features.work
VERIFY_FILES = [  # fixed before running: first base file of each source/class
    ("figshare_vowels", "HC"), ("figshare_vowels", "PD"), ("ahh_figshare", "HC"), ("ahh_figshare", "PD"),
    ("kcl_ReadText", "HC")]
DEPLOYED = {"figshare_vowels": "PD_vs_HC_vowels", "ahh_figshare": "PD_vs_HC_AHH", "kcl_ReadText": "PD_vs_HC_text"}


def condition_features(path: str) -> list[float] | None:
    """Same load and ReadText trimming as the extractor; then recording-condition descriptors."""
    y, sr = librosa.load(path, sr=None, mono=True)
    if len(y) / float(sr) < 1.0:
        return None
    if "ReadText" in path.replace("\\", "/"):
        y = y[min(len(y), int(33.0 * sr)):]
        if len(y) / float(sr) < 1.0:
            return None
    rms = librosa.feature.rms(y=y)[0]
    return [len(y) / float(sr), float(rms.mean()), float(rms.std()), float(np.max(np.abs(y))),
            float(sr), float(np.percentile(rms, 10))]


def work(path: str, scripts_dir: str) -> dict:
    """Runs in a worker process; imports by name so nothing exec-built is pickled."""
    import sys
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    warnings.filterwarnings("ignore")
    import common as cm
    import v4_features as v4
    f = cm.extract_features_for_file(path)
    c = v4.condition_features(path)
    return {"path": path, "features": None if f is None else [float(v) for v in f],
            "conditions": c}


def extract_all() -> dict:
    done = load_ckpt("v4_features") or {"rows": {}}
    todo = [r["path"] for r in list_recordings() if r["path"] not in done["rows"]]
    print(f"V4: {len(done['rows'])} done, {len(todo)} to do")
    for s in range(0, len(todo), CHUNK):
        res = Parallel(n_jobs=8)(delayed(_worker())(p, SCRIPTS_DIR) for p in todo[s:s + CHUNK])
        for r in res:
            done["rows"][r["path"]] = r
        save_ckpt("v4_features", done)
        print(f"  {len(done['rows'])} files saved", flush=True)
    done["feature_names"] = FEATURE_NAMES
    done["condition_names"] = CONDITION_NAMES
    save_ckpt("v4_features", done)
    return done


def verify(feats: dict) -> dict:
    warnings.filterwarnings("ignore")
    rows = list_recordings()
    app_extract = load_app_extractor()
    out = {"files": [], "note": ("Deployed joblib pipelines expect 36 inputs; their StandardScaler means show the "
                                 "33-feature layout of extract_features_for_file + 3 zero columns (scale 1). "
                                 "app.py's extract_features is a different function (MFCC first, pyin, spectral "
                                 "features, sr=22050).")}
    for ds, lab in VERIFY_FILES:
        r = next(x for x in rows if x["dataset"] == ds and x["label"] == lab and x["variant"] == "base")
        again = np.array(extract_features_for_file(r["path"]), dtype=float)
        cached = np.array(feats["rows"][r["path"]]["features"], dtype=float)
        ours36 = np.concatenate([again, np.zeros(3)])[None, :]
        app36 = app_extract(r["path"])
        model = joblib.load(NEUROTRACE / "voice_models" / f"{DEPLOYED[ds]}.joblib")
        sc = model.steps[0][1]
        z_ours = (ours36 - sc.mean_) / sc.scale_
        entry = {"file": r["path"], "dataset": ds, "label": lab, "deployed_model": DEPLOYED[ds],
                 "max_abs_diff_recompute_vs_cache": float(np.max(np.abs(again - cached))),
                 "max_abs_z_vs_deployed_scaler_ours": float(np.max(np.abs(z_ours))),
                 "deployed_pred_from_ours": int(model.predict(ours36)[0]),
                 "deployed_proba_pd_from_ours": float(model.predict_proba(ours36)[0, 1])}
        if app36 is not None:
            z_app = (app36 - sc.mean_) / sc.scale_
            entry.update({"max_abs_diff_ours_vs_app_py_extractor": float(np.max(np.abs(ours36 - app36))),
                          "max_abs_z_vs_deployed_scaler_app_py": float(np.max(np.abs(z_app))),
                          "deployed_pred_from_app_py": int(model.predict(app36)[0]),
                          "deployed_proba_pd_from_app_py": float(model.predict_proba(app36)[0, 1])})
        else:
            entry["app_py_extractor"] = "returned None"
        out["files"].append(entry)
        print(entry)
    out["max_abs_diff_recompute_vs_cache"] = max(e["max_abs_diff_recompute_vs_cache"] for e in out["files"])
    out["max_abs_diff_ours_vs_app_py_extractor"] = max(e.get("max_abs_diff_ours_vs_app_py_extractor", np.nan)
                                                       for e in out["files"])
    return out


if __name__ == "__main__":
    feats = load_ckpt("v4_features")
    if feats is None or "feature_names" not in feats:
        feats = extract_all()
    rows = feats["rows"].values()
    out = {"n_files": len(feats["rows"]),
           "n_extractor_returned_none": sum(r["features"] is None for r in rows),
           "n_nan_features": sum(r["features"] is not None and not np.all(np.isfinite(r["features"])) for r in rows)}
    if load_ckpt("v4_verify") is None:
        out["verification"] = verify(feats)
        save_ckpt("v4_verify", out)
    print({k: v for k, v in out.items() if k != "verification"})
