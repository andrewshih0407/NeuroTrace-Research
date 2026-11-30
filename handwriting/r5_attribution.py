"""
Round 5, analyses 2 and 3: attribution for MODEL A only, on ORIGINAL images.

Fixed before running:
  Input   exactly model A's input: keras load_img(target_size=224), float 0-255.
  Heads   repeat-0 outer folds of the round-4 protocol (StratifiedGroupKFold(5),
          seed 42, sklearn 1.8.0); each image is attributed with the head fitted
          on the folds that exclude its participant (asserted).
  Logit   head on the B0 global-average-pooled top_activation:
          logit = pooled . (coef / scale) + (intercept - sum(coef * mean / scale)).
          Checked numerically against model A's predict_proba before use.
  Target  the TRUE class (logit for PD, -logit for healthy), as in round 3.
  Methods (a) Grad-CAM at top_activation (7x7)
          (b) Grad-CAM at block5e_add  (14x14, last block output at 14x14)
          (c) Grad-CAM at block3b_add  (28x28, last block output at 28x28)
          (d) Integrated Gradients, 50 steps (alphas k/50, k=1..50), baseline an
              all-white image (255), sum |attr| over channels.
  Maps    Grad-CAM: relu(sum_k mean(dT/dA_k) A_k), bicubic to 224, min-max.
          IG: min-max of the 224x224 map. (Min-max for all four, as round 3.)
  Statistic  round-3 localisation unchanged: on-ink share of non-negative mass
          minus ink coverage, per image; participant-clustered bootstrap CI
          (2000, seed 0) and Wilcoxon signed-rank. Ink = the round-5 patient-ink
          mask computed on the 224 input.
  Deletion  methods (b) and (d). Fractions 5/10/20/40 % of the 224x224 pixels,
          most-attributed first (stable sort), replaced by the image's background
          colour = per-channel median of the pixels outside the Otsu-dark mask.
          Random comparison: 10 draws of the same number of uniformly random
          pixels (nested across fractions within a draw; rng seed 1000 + image
          index). Curves include fraction 0 (the unmodified image). Area between
          curves = trapezoid integral over the fraction axis of
          [mean random P(true)] - [attributed P(true)]; positive = deleting the
          attributed pixels hurts the true class more than random deletion.
"""
import numpy as np

import evaluate_cv
from ensemble_cv import _folds
from r5_variants import otsu_dark, patient_ink

LAYERS = {"a_gradcam_7x7": "top_activation", "b_gradcam_14x14": "block5e_add",
          "c_gradcam_28x28": "block3b_add"}
METHODS = ("a_gradcam_7x7", "b_gradcam_14x14", "c_gradcam_28x28", "d_ig")
DELETION_METHODS = ("b_gradcam_14x14", "d_ig")
FRACTIONS = (0.0, 0.05, 0.10, 0.20, 0.40)
N_RANDOM = 10
IG_STEPS = 50
IMG = 224

_MODEL = {}


def tf_model():
    if "m" not in _MODEL:
        import tensorflow as tf
        from tensorflow.keras.applications import EfficientNetV2B0

        base = EfficientNetV2B0(include_top=False, weights="imagenet",
                                input_shape=(IMG, IMG, 3), pooling=None)
        outs = [base.get_layer(LAYERS[m]).output for m in METHODS[:3]]
        _MODEL["m"] = tf.keras.Model(base.input, outs)
    return _MODEL["m"]


def heldout_heads(Xa, y, g):
    """Repeat-0 outer folds; one model-A head per fold, participant excluded."""
    fold_of = np.full(len(y), -1)
    heads = []
    for k, (tr, te) in enumerate(_folds(y, g, 0)):
        assert set(g[tr]).isdisjoint(set(g[te])), "participant leak"
        h = evaluate_cv.head()
        h.fit(Xa[tr], y[tr])
        heads.append(h)
        fold_of[te] = k
    assert (fold_of >= 0).all()
    return heads, fold_of


def linear_head(h):
    sc, lr = h.named_steps["standardscaler"], h.named_steps["logisticregression"]
    w = lr.coef_[0] / sc.scale_
    b = lr.intercept_[0] - float(np.sum(lr.coef_[0] * sc.mean_ / sc.scale_))
    return w.astype("float32"), np.float32(b)


def _minmax(M):
    lo, hi = float(M.min()), float(M.max())
    return (M - lo) / (hi - lo) if hi > lo else np.zeros_like(M)


def gradcam_maps(x, w, b, sign):
    """Three Grad-CAM maps for one image (x: 224x224x3 float32)."""
    import cv2
    import tensorflow as tf

    model = tf_model()
    xt = tf.convert_to_tensor(x[None])
    with tf.GradientTape() as tape:
        acts = model(xt, training=False)
        tape.watch(acts)
        logit = tf.reduce_sum(tf.reduce_mean(acts[0], axis=(1, 2)) * w) + b
        target = sign * logit
    grads = tape.gradient(target, acts)
    maps = {}
    for name, A, G in zip(METHODS[:3], acts, grads):
        alpha = tf.reduce_mean(G[0], axis=(0, 1))
        cam = tf.nn.relu(tf.reduce_sum(A[0] * alpha, axis=-1)).numpy()
        maps[name] = _minmax(cv2.resize(cam.astype("float32"), (IMG, IMG),
                                        interpolation=cv2.INTER_CUBIC))
    return maps, float(logit.numpy())


def ig_map(x, w, b, sign, steps=IG_STEPS, chunk=25):
    import tensorflow as tf

    model = tf_model()
    x0 = np.full_like(x, 255.0)
    alphas = (np.arange(1, steps + 1, dtype="float32") / steps)[:, None, None, None]
    total = np.zeros_like(x)
    for i in range(0, steps, chunk):
        xs = tf.convert_to_tensor(x0[None] + alphas[i:i + chunk] * (x - x0)[None])
        with tf.GradientTape() as tape:
            tape.watch(xs)
            top = model(xs, training=False)[0]
            t = sign * (tf.reduce_sum(tf.reduce_mean(top, axis=(1, 2)) * w, axis=1) + b)
        total += tape.gradient(t, xs).numpy().sum(axis=0)
    attr = (x - x0) * total / steps
    return _minmax(np.abs(attr).sum(axis=-1))


def prob_true(xs, w, b, sign, batch=48):
    model = tf_model()
    out = []
    for i in range(0, len(xs), batch):
        top = model(xs[i:i + batch], training=False)[0].numpy()
        logit = top.mean(axis=(1, 2)) @ w + b
        out.append(1.0 / (1.0 + np.exp(-sign * logit)))
    return np.concatenate(out)


def deletion(x, maps, w, b, sign, seed):
    """Deletion curves for DELETION_METHODS plus the shared random baseline."""
    n_px = IMG * IMG
    u8 = np.clip(x, 0, 255).astype(np.uint8)
    paper = ~otsu_dark(u8)
    bg = np.median(x[paper] if paper.any() else x.reshape(-1, 3), axis=0)
    counts = [int(round(f * n_px)) for f in FRACTIONS[1:]]
    batch, tags = [], []
    for m in DELETION_METHODS:
        order = np.argsort(-maps[m].ravel(), kind="stable")
        for f, n in zip(FRACTIONS[1:], counts):
            batch.append(_erase(x, order[:n], bg)); tags.append((m, f))
    rng = np.random.default_rng(seed)
    for d in range(N_RANDOM):
        perm = rng.permutation(n_px)
        for f, n in zip(FRACTIONS[1:], counts):
            batch.append(_erase(x, perm[:n], bg)); tags.append(("random", f, d))
    p = prob_true(np.stack(batch), w, b, sign)
    p0 = float(prob_true(x[None], w, b, sign)[0])
    curves = {m: [p0] + [float(p[tags.index((m, f))]) for f in FRACTIONS[1:]]
              for m in DELETION_METHODS}
    rand = np.array([[p[tags.index(("random", f, d))] for f in FRACTIONS[1:]]
                     for d in range(N_RANDOM)])
    curves["random_mean"] = [p0] + rand.mean(axis=0).tolist()
    abc = {m: float(np.trapezoid(np.array(curves["random_mean"]) - np.array(curves[m]),
                             FRACTIONS)) for m in DELETION_METHODS}
    return curves, abc


def _erase(x, flat_idx, bg):
    out = x.reshape(-1, 3).copy()
    out[flat_idx] = bg
    return out.reshape(x.shape)


def on_ink(M, mask):
    P = np.clip(np.asarray(M, dtype="float64"), 0, None)
    tot = P.sum()
    return float(P[mask].sum() / tot) if tot > 0 else float("nan")


def attribute_cohort(cohort, paths, y, g, Xa, keep_maps=(), log=print):
    """Per-image localisation and deletion results for one cohort."""
    heads, fold_of = heldout_heads(Xa, y, g)
    lin = [linear_head(h) for h in heads]
    rows, kept = [], {}
    for i in range(len(paths)):
        # One image at a time (same loader, same pixels): keeps memory flat.
        X = {i: evaluate_cv._load_batch([paths[i]])[0]}
        w, b = lin[fold_of[i]]
        sign = 1.0 if y[i] == 1 else -1.0
        maps, logit = gradcam_maps(X[i], w, b, sign)
        p_ref = heads[fold_of[i]].predict_proba(Xa[i:i + 1])[0, 1]
        assert abs(1 / (1 + np.exp(-logit)) - p_ref) < 1e-3, \
            f"{cohort} image {i}: TF logit does not reproduce model A"
        maps["d_ig"] = ig_map(X[i], w, b, sign)
        mask = patient_ink(np.clip(X[i], 0, 255).astype(np.uint8), cohort)
        cov = float(mask.mean())
        curves, abc = deletion(X[i], maps, w, b, sign, seed=1000 + i)
        rows.append({"i": i, "subject": str(g[i]), "y": int(y[i]),
                     "p_true": float(1 / (1 + np.exp(-sign * logit))),
                     "coverage": cov,
                     "on_ink": {m: on_ink(maps[m], mask) for m in METHODS},
                     "deletion_curves": curves, "abc": abc})
        if i in keep_maps:
            kept[i] = {"img": X[i].astype(np.uint8), "mask": mask, **maps}
        if (i + 1) % 50 == 0 or i + 1 == len(paths):
            log(f"    {cohort}: {i + 1}/{len(paths)} attributed")
    return rows, kept


def cluster_ci(vals, subjects, n_boot=2000, seed=0):
    subs = np.array(sorted(set(subjects)))
    by = {s: np.where(subjects == s)[0] for s in subs}
    rng = np.random.default_rng(seed)
    means = [vals[np.concatenate([by[s] for s in rng.choice(subs, len(subs))])].mean()
             for _ in range(n_boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def summarise_cohort(rows):
    from scipy.stats import wilcoxon

    subj = np.array([r["subject"] for r in rows])
    cov = np.array([r["coverage"] for r in rows])
    out = {"n_images": len(rows), "n_subjects": int(len(set(subj))),
           "mean_coverage": float(cov.mean()), "localisation": {}, "deletion": {}}
    for m in METHODS:
        oi = np.array([r["on_ink"][m] for r in rows])
        ok = ~np.isnan(oi)
        d = oi[ok] - cov[ok]
        lo, hi = cluster_ci(d, subj[ok])
        try:
            p = float(wilcoxon(d).pvalue)
        except ValueError:
            p = float("nan")
        out["localisation"][m] = {"n": int(ok.sum()), "mean_on_ink": float(oi[ok].mean()),
                                  "mean_diff": float(d.mean()), "ci": [lo, hi],
                                  "wilcoxon_p": p, "frac_above": float((d > 0).mean())}
    for m in DELETION_METHODS:
        a = np.array([r["abc"][m] for r in rows])
        lo, hi = cluster_ci(a, subj)
        curves = np.array([r["deletion_curves"][m] for r in rows]).mean(axis=0)
        rnd = np.array([r["deletion_curves"]["random_mean"] for r in rows]).mean(axis=0)
        out["deletion"][m] = {"mean_abc": float(a.mean()), "ci": [lo, hi],
                              "mean_curve": curves.tolist(), "mean_random_curve": rnd.tolist()}
    return out
