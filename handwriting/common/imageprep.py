"""
Image preprocessing variants and embedding-time augmented views.

WHY THIS EXISTS

  The frozen-backbone pipeline feeds pen-on-paper drawings to an ImageNet
  network. ImageNet statistics were learned on natural photographs; a black
  ballpoint trace on off-white paper is almost all background, low contrast,
  and thin. Several cheap, purely deterministic transforms may suit it better,
  so the inner loop is allowed to choose between them.

  Every function here is a FIXED, LABEL-INDEPENDENT, PER-IMAGE transform. It
  learns nothing from the data -- no dataset statistics, no fitted parameters.
  That is what makes it safe to run once over all images and cache the result
  outside the cross-validation loop. Anything that *fits* (scaler, PCA, the
  classifier) stays inside the training fold; see improve_cv.py.

PREPROCESS VARIANTS
  raw      resize only (what the current pipeline does)
  pad      crop to the ink bounding box, then letterbox to square
  otsu     Otsu binarise, invert -> white strokes on black
  clahe    CLAHE contrast normalisation on the grey channel
  dilate   Otsu binarise, invert, then thicken strokes by dilation

  A plain bounding-box crop was implemented and measured first, and it is a
  no-op on all three datasets: the shipped images are already tight on the
  ink (median 1.000 of the area retained for meander, spiral and wave; worst
  case 0.941). It is folded into "pad" rather than wasting a fifth of the
  extraction budget on near-duplicate features.

  "pad" is the variant that actually changes these images. Wave drawings are
  512 x ~250, so resizing to a 224 square squashes them roughly 2:1 and makes
  the original image height -- which is class-correlated, subject-level AUC
  0.615 on wave from geometry alone -- part of what the backbone sees.
  Letterboxing preserves stroke aspect instead.

AUGMENTED VIEWS (for embedding-time test-time augmentation)
  id, hflip, rot+8, rot-8, zoom
  View 0 ("id") is the plain image, so a no-augmentation configuration costs
  nothing extra -- it is just the first view.
"""
import cv2
import numpy as np
from PIL import Image

PREPROCS = ("raw", "pad", "otsu", "clahe", "dilate")
VIEWS = ("id", "hflip", "rot+8", "rot-8", "zoom")


# ------------------------------------------------------------------ loading ---

def load_rgb(path):
    """Open as uint8 RGB, compositing any alpha channel onto white paper.

    The spiral/wave sets contain 9 RGBA PNGs, all healthy. Their alpha is
    effectively opaque (min 196/255) so naive alpha-dropping and white
    compositing agree, but compositing is the correct operation and removes
    any chance that the RGBA/RGB distinction becomes a class shortcut.
    """
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


# ------------------------------------------------------------ preprocessing ---

def _grey(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _ink_mask(rgb):
    """Otsu mask, True where ink is. Strokes are dark on light paper."""
    g = _grey(rgb)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return th > 0


def _crop_to_ink(rgb, margin=0.04):
    mask = _ink_mask(rgb)
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:                       # nothing found; leave the image alone
        return rgb
    h, w = mask.shape
    my, mx = int(margin * h), int(margin * w)
    y0, y1 = max(0, ys.min() - my), min(h, ys.max() + 1 + my)
    x0, x1 = max(0, xs.min() - mx), min(w, xs.max() + 1 + mx)
    if y1 - y0 < 8 or x1 - x0 < 8:
        return rgb
    return rgb[y0:y1, x0:x1]


def _border_fill(rgb, band=4):
    """Median colour of the image border -- paper white, or black once inverted."""
    edges = np.concatenate([
        rgb[:band].reshape(-1, 3), rgb[-band:].reshape(-1, 3),
        rgb[:, :band].reshape(-1, 3), rgb[:, -band:].reshape(-1, 3),
    ])
    return np.median(edges, axis=0).astype(np.uint8)


def _crop_and_pad(rgb):
    """Crop to the ink, then letterbox to a square so resizing cannot squash it."""
    a = _crop_to_ink(rgb)
    h, w = a.shape[:2]
    if h == w:
        return a
    side = max(h, w)
    fill = _border_fill(a)
    out = np.empty((side, side, 3), dtype=np.uint8)
    out[:, :] = fill
    y0, x0 = (side - h) // 2, (side - w) // 2
    out[y0:y0 + h, x0:x0 + w] = a
    return out


def _binarise_inverted(rgb):
    """White strokes on a black field."""
    return np.repeat((_ink_mask(rgb).astype(np.uint8) * 255)[:, :, None], 3, axis=2)


def _clahe(rgb):
    g = _grey(rgb)
    out = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    return np.repeat(out[:, :, None], 3, axis=2)


def _thicken(rgb, frac=0.006):
    """Binarise-invert, then dilate with a kernel scaled to the image size."""
    b = _binarise_inverted(rgb)
    k = max(2, int(round(frac * max(b.shape[:2]))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(b, kernel, iterations=1)


_PREPROC_FN = {
    "raw": lambda a: a,
    "pad": _crop_and_pad,
    "otsu": _binarise_inverted,
    "clahe": _clahe,
    "dilate": _thicken,
}


def preprocess(rgb, kind):
    if kind not in _PREPROC_FN:
        raise KeyError(f"unknown preprocess {kind!r}; expected one of {PREPROCS}")
    return _PREPROC_FN[kind](rgb)


# -------------------------------------------------------------------- views ---

def _rotate(rgb, deg):
    h, w = rgb.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, 1.0)
    # BORDER_REPLICATE keeps the corner fill consistent with the image polarity
    # (white paper stays white, an inverted binary image stays black).
    return cv2.warpAffine(rgb, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _zoom(rgb, factor=1.15):
    h, w = rgb.shape[:2]
    ch, cw = int(h / factor), int(w / factor)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return rgb[y0:y0 + ch, x0:x0 + cw]


_VIEW_FN = {
    "id": lambda a: a,
    "hflip": lambda a: cv2.flip(a, 1),
    "rot+8": lambda a: _rotate(a, 8.0),
    "rot-8": lambda a: _rotate(a, -8.0),
    "zoom": _zoom,
}


def apply_view(rgb, view):
    if view not in _VIEW_FN:
        raise KeyError(f"unknown view {view!r}; expected one of {VIEWS}")
    return _VIEW_FN[view](rgb)


# ------------------------------------------------------------------- public ---

def prepare(path, preproc="raw", view="id", size=224):
    """path -> uint8 RGB array of shape (size, size, 3), ready for a backbone.

    Order is: load -> preprocess -> geometric view -> resize. Rotating before
    the resize avoids compounding two resamplings.
    """
    a = load_rgb(path)
    a = preprocess(a, preproc)
    a = apply_view(a, view)
    return cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA)


def prepare_batch(paths, preproc="raw", view="id", size=224):
    out = np.zeros((len(paths), size, size, 3), dtype=np.uint8)
    for i, p in enumerate(paths):
        out[i] = prepare(p, preproc, view, size)
    return out
