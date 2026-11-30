"""
Round 9 POST-HOC diagnostic (NOT pre-registered; added after seeing E2 = AUC 1.000 on 38 Italian persons, which is
implausibly perfect). Question: can the recording conditions alone, with no speech at all, separate PD from
elderly controls in the Italian 16 kHz files? If yes, E2 / E4b measure recording sessions, not disease.

Features per recording, from NON-SPEECH samples only (complement of librosa.effects.split(top_db=30)):
log RMS, spectral centroid, spectral rolloff (85%), spectral flatness, and the 40-band log-mel mean.
Recordings with < 0.2 s of non-speech are dropped. Same person-split CV as E2 (StratifiedGroupKFold(5) x 3,
seeds 42-44, inner GroupKFold(3) for C, median imputer + scaler + LR). Person score = mean recording probability.
Reading (B1/B2) and /a/ (VA1/VA2), PD vs EHC, 16 kHz-native. Output results/round9_silence_diagnostic.txt.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r9_external as R  # noqa: E402
from common import RESULTS  # noqa: E402

OUT = RESULTS / "round9_silence_diagnostic.txt"


def silence_features(path: str) -> np.ndarray | None:
    import librosa
    y, sr = librosa.load(path, sr=None, mono=True)
    keep = np.ones(len(y), bool)
    for a, b in librosa.effects.split(y, top_db=30):
        keep[a:b] = False
    s = y[keep]
    if len(s) < 0.2 * sr:
        return None
    rms = np.log(np.sqrt(np.mean(s ** 2)) + 1e-10)
    cen = librosa.feature.spectral_centroid(y=s, sr=sr).mean()
    rol = librosa.feature.spectral_rolloff(y=s, sr=sr).mean()
    flat = librosa.feature.spectral_flatness(y=s).mean()
    mel = np.log(librosa.feature.melspectrogram(y=s, sr=sr, n_mels=40).mean(axis=1) + 1e-10)
    return np.concatenate([[rms, cen, rol, flat], mel])


def run(rows, task):
    sel = R.select(rows, task, {"PD", "EHC"}, True)
    X, keep = [], []
    for r in sel:
        f = silence_features(r["path"])
        if f is not None:
            X.append(f)
            keep.append(r)
    X = np.vstack(X)
    y = np.array([r["label"] for r in keep])
    g = np.array([r["person"] for r in keep])
    p = R.internal_cv(X, y, g, fset="VC")
    m, *_ = R.person_eval(g, y, p)
    return m, len(sel) - len(keep)


def main():
    warnings.filterwarnings("ignore")
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    rows = R.inventory()
    L = ["Round 9 POST-HOC diagnostic (not pre-registered): recording conditions only (non-speech samples),",
         "Italian PD vs elderly controls, 16 kHz-native, person-split CV identical to E2.", ""]
    for task in ("reading", "vowel_a"):
        m, dropped = run(rows, task)
        L.append(f"{task}: {R.fmt(m)}; recordings dropped (< 0.2 s non-speech): {dropped}")
    L += ["", "Reading: if this is near AUC 1, E2 and E4b separate recording sessions, not disease, and must not",
          "be reported as evidence of PD detection. E1 (frozen KCL model) is unaffected: it never saw Italian data."]
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
