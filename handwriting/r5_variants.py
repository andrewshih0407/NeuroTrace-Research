"""
Round 5 image variants and patient-ink masks (CLAUDE_CODE_PROMPT_ROUND5.md).

Every definition here was fixed before any round-5 number existed.

INK MASK
  Zham (archive-3 spiral/wave): greyscale -> Otsu (dark = ink) -> dilate 2 px.
  HandPD (meander, spiral): the printed template is black and the patient's
  pen is blue. Patient ink = pixels with B - R > 30, dilated 2 px. Template =
  the remaining Otsu-dark pixels. (The plan's literal rule; no darkness
  requirement is added to the blue test.)
  Dilation uses a 5x5 ellipse (radius 2), at the resolution the mask is used.

VARIANTS (built at native resolution, saved as PNG, then fed through the
exact model-A loader, keras load_img(target_size=224))
  strokes_only     white canvas, patient-ink pixels black
  strokes_erased   original with patient-ink pixels inpainted (Telea, r=5)
  size_normalized  strokes_only cropped to the ink bounding box, padded to a
                   white square, resized to 224 x 224 (INTER_AREA)
  An empty mask is kept, not dropped: strokes_only / size_normalized become a
  blank white image, strokes_erased the unchanged original.
"""
import os

import cv2
import numpy as np
from PIL import Image

BLUE_MINUS_RED = 30
DILATE_PX = 2
MAX_COVERAGE = 0.60
VARIANTS = ("strokes_only", "strokes_erased", "size_normalized")
HANDPD_COHORTS = ("meander", "handpd_spiral")


def load_rgb_like_model(path):
    """Same decoding as keras load_img: PIL convert('RGB')."""
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _dilate(mask, px=DILATE_PX):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), k, iterations=1) > 0


def otsu_dark(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _t, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return th > 0


def patient_ink(rgb, cohort):
    """Dilated patient-ink mask (bool, HxW)."""
    if cohort in HANDPD_COHORTS:
        a = rgb.astype(np.int16)
        raw = (a[:, :, 2] - a[:, :, 0]) > BLUE_MINUS_RED
    else:
        raw = otsu_dark(rgb)
    return _dilate(raw)


def template_mask(rgb, cohort):
    """HandPD printed template: dark pixels that are not patient pen."""
    if cohort not in HANDPD_COHORTS:
        return np.zeros(rgb.shape[:2], dtype=bool)
    a = rgb.astype(np.int16)
    return otsu_dark(rgb) & ~((a[:, :, 2] - a[:, :, 0]) > BLUE_MINUS_RED)


def strokes_only(rgb, ink):
    out = np.full_like(rgb, 255)
    out[ink] = 0
    return out


def strokes_erased(rgb, ink):
    if not ink.any():
        return rgb.copy()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    fixed = cv2.inpaint(bgr, ink.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
    return cv2.cvtColor(fixed, cv2.COLOR_BGR2RGB)


def size_normalized(so, ink, size=224):
    if not ink.any():
        return np.full((size, size, 3), 255, dtype=np.uint8)
    ys, xs = np.nonzero(ink)
    crop = so[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape[:2]
    side = max(h, w)
    sq = np.full((side, side, 3), 255, dtype=np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2
    sq[y0:y0 + h, x0:x0 + w] = crop
    return cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA)


def build_variants(cohort, paths, out_root):
    """Write every variant PNG once; return {variant: paths} and mask QC."""
    out = {v: [] for v in VARIANTS}
    qc = []
    for i, p in enumerate(paths):
        rgb = load_rgb_like_model(p)
        ink = patient_ink(rgb, cohort)
        cov = float(ink.mean())
        qc.append({"file": os.path.basename(p), "coverage": cov,
                   "empty": not ink.any(), "over_60pct": cov > MAX_COVERAGE})
        so = strokes_only(rgb, ink)
        imgs = {"strokes_only": so, "strokes_erased": strokes_erased(rgb, ink),
                "size_normalized": size_normalized(so, ink)}
        stem = f"{i:04d}_{os.path.splitext(os.path.basename(p))[0]}.png"
        for v, arr in imgs.items():
            d = os.path.join(out_root, cohort, v)
            os.makedirs(d, exist_ok=True)
            q = os.path.join(d, stem)
            if not os.path.exists(q):
                Image.fromarray(arr).save(q)
            out[v].append(q)
    return out, qc
