"""Round 7: verify the fixed app.py voice pipeline. For the Round 6 V4 verification files, the deployed joblib
models must give the same predictions from app.py's extract_features as from the Round 6 cached features
(extract_features_for_file + 3 zero columns). Writes checkpoints/round7/app_verify.json.
"""
from __future__ import annotations

import ast
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NEUROTRACE, list_recordings, load_ckpt  # noqa: E402
from r7_common import R7_CKPT, json_default  # noqa: E402
from v4_features import DEPLOYED, VERIFY_FILES  # noqa: E402


def load_app_functions():
    src = NEUROTRACE / "app.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in ("_training_extractor",
                                                                                 "extract_features"))
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "_TRAINING_EXTRACTOR" for t in n.targets))]
    import os
    ns = {"np": np, "os": os, "__file__": str(src)}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(src), "exec"), ns)
    return ns["extract_features"]


def main() -> None:
    warnings.filterwarnings("ignore")
    app_extract = load_app_functions()
    v4 = load_ckpt("v4_features")
    rows = list_recordings()
    models = {k: joblib.load(NEUROTRACE / "voice_models" / f"{v}.joblib") for k, v in DEPLOYED.items()}
    four = joblib.load(NEUROTRACE / "voice_models" / "Vowels_4class_HC_PD_PSP_MSA.joblib")
    out = {"files": []}
    for ds, lab in VERIFY_FILES:
        r = next(x for x in rows if x["dataset"] == ds and x["label"] == lab and x["variant"] == "base")
        app36 = app_extract(r["path"])
        cached36 = np.concatenate([np.asarray(v4["rows"][r["path"]]["features"], float), np.zeros(3)])[None, :]
        checks = [(DEPLOYED[ds], models[ds])] + ([("Vowels_4class_HC_PD_PSP_MSA", four)]
                                                 if ds == "figshare_vowels" else [])
        for name, m in checks:
            e = {"file": r["path"], "dataset": ds, "label": lab, "deployed_model": name,
                 "max_abs_diff_app_vs_round6_cache": float(np.max(np.abs(app36 - cached36))),
                 "pred_app": m.predict(app36)[0], "pred_round6_cache": m.predict(cached36)[0],
                 "proba_app": m.predict_proba(app36)[0], "proba_round6_cache": m.predict_proba(cached36)[0]}
            e["same_prediction"] = bool(e["pred_app"] == e["pred_round6_cache"])
            e["max_abs_proba_diff"] = float(np.max(np.abs(e["proba_app"] - e["proba_round6_cache"])))
            out["files"].append(e)
            print({k: v for k, v in e.items() if k != "file"})
    out["all_same_prediction"] = all(e["same_prediction"] for e in out["files"])
    out["max_abs_feature_diff"] = max(e["max_abs_diff_app_vs_round6_cache"] for e in out["files"])
    out["max_abs_proba_diff"] = max(e["max_abs_proba_diff"] for e in out["files"])
    (R7_CKPT / "app_verify.json").write_text(json.dumps(out, indent=1, default=json_default), encoding="utf-8")
    print("all same prediction:", out["all_same_prediction"], "max feature diff:", out["max_abs_feature_diff"])


if __name__ == "__main__":
    main()
