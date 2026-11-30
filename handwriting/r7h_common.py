"""
Round 7 PART H7 shared pieces. Written 2026-11-28, before any Round 7 handwriting number existed and
before ink mask v2 was applied to any NewHandPD image.

All Round 6 rules still apply: split by PERSON, StratifiedGroupKFold(5) x 3 (seeds 42-44, the round-4
folds), everything that learns is fit inside the training fold, report every number, never overwrite.

H7.1 INK MASK v2 (the plan's rule, with these pre-stated details)
  gray      = OpenCV RGB->gray of the image as model A decodes it (PIL convert('RGB')), native size.
  flattened = gray / background * 255, clipped to 0..255, where background = grayscale morphological
              closing of gray with a 25 x 25 ellipse (removes dark lines thinner than 25 px).
  dark      = Otsu threshold on the flattened image (pixels darker than the threshold).
  HandPD-family sheets (HandPD meander/spiral and NewHandPD meander/spiral):
      template = dark AND chroma < 25, chroma = max(R,G,B) - min(R,G,B). 25 = the 95th percentile of
                 chroma of the Round-5 HandPD template pixels (Otsu-dark and not blue), pooled over every
                 8th HandPD meander and spiral image (label-free, HandPD only; pen pixels are >= 31).
      raw ink  = (B - R > 30, the HandPD blue rule) OR (dark AND NOT template)
  Zham sheets (no printed template, greyscale scans): raw ink = blue rule OR dark (template is empty;
      the chroma test cannot apply to greyscale images, where every pixel has chroma 0).
  ink v2 = raw ink dilated 2 px (5 x 5 ellipse), as Round 5.
  QC: coverage = fraction of ink-v2 pixels at native size, mean per cohort and NewHandPD scan style
      (round4.scan_style). Pass when, for BOTH meander and spiral, the white-paper NewHandPD mean coverage
      is within 0.5x - 2x of the HandPD training mean coverage under ink v2. If either fails, the mask is
      reported as failed and H7.2 stops; H7.3 then runs on the Round 5 strokes-only input instead.
      NewHandPD set = the round-4 SHA-1-deduplicated set (the H3 external set).
H7.2  strokes-only v2 = white canvas, ink-v2 pixels black (Round 5 construction). Model A grouped CV on
      all five cohorts (fusion = round4.fused_A of meander and spiral), side by side with the original
      arm (Round 6 H3 reps) and McNemar vs original. External: model A trained once on all 92 HandPD
      subjects' strokes-only v2 images, scores NewHandPD strokes-only v2 once; specificity by scan style.
H7.3  candidates on the strokes-only input (v2 if QC passed): frozen EfficientNetV2-B0 (Keras, round-4
      embeddings + round-4 head), frozen EfficientNetV2-S and ConvNeXt-T (torchvision ImageNet weights,
      common/backbones.py, identity view, 'raw' preprocessing, GPU), each with the round-4 head
      (StandardScaler + LogisticRegression C=1 balanced); and the mean of the three heads' image log-odds.
      Selection: on each outer training fold an inner GroupKFold(3) by person; subject score = mean image
      probability; metric = subject balanced accuracy at 0.5; ties go to the earlier candidate in the order
      B0, S, ConvNeXt-T, mean. The winner is refit on the outer training fold and scores the outer test
      fold. Each candidate's own outer-CV result is reported as "not a selection-free estimate".
      HandPD fusion of the selected models: per repeat round4.fused_A of the meander and spiral selected
      OOF probabilities.
"""
import os

import cv2
import numpy as np

import config
from improve_cv import OUT_DIR

PARTIAL = os.path.join(OUT_DIR, "_round7_partial")
VARIANT_ROOT_R7 = os.path.join(config.DATA_DIR, "round7_variants")
SUMMARY = os.path.join(OUT_DIR, "round7_handwriting_summary.txt")
METRICS = os.path.join(OUT_DIR, "round7_handwriting_metrics.json")
IMAGE_COHORTS = ("meander", "handpd_spiral", "spiral", "wave")
HANDPD_FAMILY = ("meander", "handpd_spiral", "newhandpd_meander", "newhandpd_spiral")
CLOSE_PX = 25
CHROMA_TEMPLATE = 25
BLUE_MINUS_RED = 30
DILATE_PX = 2
QC_LOW, QC_HIGH = 0.5, 2.0
CANDIDATES = ("effnetv2b0", "effnetv2s", "convnext_t", "mean_logodds")
REPEATS = 3
N_BOOT = 2000
os.makedirs(PARTIAL, exist_ok=True)
os.makedirs(VARIANT_ROOT_R7, exist_ok=True)


def _ellipse(px):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px, px))


def ink_v2(rgb, family):
    """Ink mask v2 (bool HxW). family: a cohort name; HANDPD_FAMILY members get template exclusion."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, _ellipse(CLOSE_PX))
    flat = np.clip(gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0) * 255.0, 0, 255).astype(np.uint8)
    _t, th = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark = th > 0
    a = rgb.astype(np.int16)
    blue = (a[:, :, 2] - a[:, :, 0]) > BLUE_MINUS_RED
    if family in HANDPD_FAMILY:
        chroma = a.max(axis=2) - a.min(axis=2)
        raw = blue | (dark & (chroma >= CHROMA_TEMPLATE))
    else:
        raw = blue | dark
    return cv2.dilate(raw.astype(np.uint8), _ellipse(2 * DILATE_PX + 1), iterations=1) > 0
