"""
Round 6 PART H shared pieces (CLAUDE_CODE_PROMPT_ROUND6.md). Fixed before any round-6
handwriting number existed.

Model A everywhere: frozen EfficientNetV2-B0 (Keras, CPU on native Windows) + logistic
C=1 balanced, threshold 0.5; round-4 folds StratifiedGroupKFold(5) x 3, seeds 42..44,
sklearn 1.8.0. Subject score = mean OOF probability over a person's images and repeats.
All metrics come from round4.block (Clopper-Pearson accuracy, 2000-draw participant
bootstrap AUC CI, seed 0) and round5.exact_mcnemar, so numbers are comparable.

Pre-stated choices where the plan was silent (set before running):
  H1  NewHandPD = its meander and spiral images (the parts this project uses; circles
      are not a task here). Person namespaces: handpd:<id> (meander and spiral share
      ids), zham:<label>_<id> (spiral and wave share ids), newhandpd:<H|P><n>.
      pHash = imagehash.phash on PIL RGB, hash_size 8 (64 bit); flag Hamming <= 6.
  H2  dark = Otsu-dark (template + ink) OR the HandPD blue-pen rule (B - R > 30);
      dilated 20 px (ellipse, native resolution); everything except the far background
      set to the per-channel median of the whole image.
  H3  external primary set = round-4 SHA-1-deduplicated NewHandPD; also reported without
      any NewHandPD subject that H1 flags as a near-duplicate of a HandPD image.
  H4  Grad-CAM 14x14 (block5e_add) and 28x28 (block3b_add) on the strokes-only model;
      ink mask = Otsu-dark of the strokes-only input dilated 2 px (all strokes-only ink
      is patient ink). No Integrated Gradients. Fusion has no images, so attribution
      covers the four image cohorts.
"""
import json
import os

import numpy as np

import config
from improve_cv import OUT_DIR

PARTIAL = os.path.join(OUT_DIR, "_round6_partial")
VARIANT_ROOT_R5 = os.path.join(config.DATA_DIR, "round5_variants")
VARIANT_ROOT_R6 = os.path.join(config.DATA_DIR, "round6_variants")
R5_REFERENCE = os.path.join(OUT_DIR, "_round5_partial", "analysis1.json")
SUMMARY = os.path.join(OUT_DIR, "round6_handwriting_summary.txt")
METRICS = os.path.join(OUT_DIR, "round6_handwriting_metrics.json")
FIG_DIR = OUT_DIR
IMAGE_COHORTS = ("meander", "handpd_spiral", "spiral", "wave")
COHORTS = IMAGE_COHORTS + ("fusion",)
REPEATS = 3
N_BOOT = 2000
PHASH_MAX = 6
BG_DILATE_PX = 20
BG_CONFIRMED, BG_NONE = 0.75, 0.65
os.makedirs(PARTIAL, exist_ok=True)


def namespace(cohort):
    return {"meander": "handpd", "handpd_spiral": "handpd", "spiral": "zham", "wave": "zham"}[cohort]


def ckpt(name):
    return os.path.join(PARTIAL, f"{name}.json")


def load(name):
    p = ckpt(name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def save(name, obj):
    tmp = ckpt(name) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=_default)
    os.replace(tmp, ckpt(name))


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def save_reps(name, reps):
    np.savez_compressed(os.path.join(PARTIAL, f"{name}_reps.npz"), reps=np.asarray(reps))


def load_reps(name):
    p = os.path.join(PARTIAL, f"{name}_reps.npz")
    return list(np.load(p)["reps"]) if os.path.exists(p) else None


def log(msg):
    print(msg, flush=True)
