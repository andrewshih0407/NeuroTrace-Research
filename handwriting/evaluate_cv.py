"""
Subject-grouped, repeated cross-validated evaluation. THIS is the analysis the
manuscript should report. It supersedes evaluate_subject_level.py, which used a
single split and produced unstable, partly degenerate results.

WHY THIS DESIGN

  Small data. After deduplication the cohorts are:
      meander   368 drawings from   92 subjects (18 healthy / 74 Parkinson)
      spiral    102 drawings from   28 subjects (13 healthy / 15 Parkinson)
      wave      102 drawings from   28 subjects (13 healthy / 15 Parkinson)
  A single 20% test split leaves 4 healthy meander subjects and ~6 spiral
  subjects. Nothing estimated from that is stable. Repeated grouped k-fold uses
  every subject as a test case exactly once per repeat.

  Frozen backbone. Fine-tuning 6M EfficientNetV2-B0 parameters on ~57 training
  images does not work -- it produced chance-level AUCs. Here the ImageNet
  backbone is a FIXED feature extractor (1280-d pooled embedding, computed once
  and cached) and only a regularized logistic head is trained per fold. That is
  the standard, defensible choice at this sample size, and it makes the whole
  cross-validation run in minutes instead of overnight.

  Subject grouping everywhere. Meander groups on the HandPD subject id
  (0098-5.jpg -> 0098). Spiral/wave group on the participant encoded in the
  filename (V01HE02 -> healthy V01). Note the dataset's own training/testing
  folders are NOT used: 25 of 28 spiral subjects appear in both, so that split
  is leaky by construction. Folds are built over the pooled images instead.

  Fixed 0.5 threshold. Tuning the cutoff on a 15-image validation fold is what
  produced the 0%-specificity results before. The head is fit with balanced
  class weights, so 0.5 is the principled operating point. AUC is reported as
  the threshold-free summary.

OUTPUT
  results_cv/summary.txt   paste-ready sentences
  results_cv/metrics.json  every number
  results_cv/roc_*.png     300 DPI
  results_cv/cm_*.png      300 DPI

USAGE
  python evaluate_cv.py                 # ~5 min on CPU, embeddings cached
  python evaluate_cv.py --repeats 5
"""
import argparse
import json
import os

import numpy as np

import config
from common.dataio import list_drawing_all, list_meander, meander_subject_id, summarize
from common.metrics import bootstrap_auc_ci, fmt_pct, mcnemar, proportion_ci

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "results_cv")
CACHE_DIR = os.path.join(HERE, "data", "_embeddings")
IMG_SIZE = 224
N_SPLITS = 5
SEED = 42


# ---------------------------------------------------------------- features ---

def _load_batch(paths):
    from tensorflow.keras.preprocessing.image import img_to_array, load_img

    arr = np.zeros((len(paths), IMG_SIZE, IMG_SIZE, 3), dtype="float32")
    for i, p in enumerate(paths):
        arr[i] = img_to_array(load_img(p, target_size=(IMG_SIZE, IMG_SIZE)))
    return arr


def embeddings(task, paths, batch=32):
    """1280-d EfficientNetV2-B0 pooled features. Cached to disk by task."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"{task}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if list(z["paths"]) == list(paths):
            print(f"    embeddings: loaded from cache ({z['X'].shape})")
            return z["X"]

    from tensorflow.keras.applications import EfficientNetV2B0

    print(f"    embeddings: computing for {len(paths)} images (one time) ...")
    base = EfficientNetV2B0(
        include_top=False, weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3), pooling="avg",
    )
    feats = []
    for i in range(0, len(paths), batch):
        feats.append(base.predict(_load_batch(paths[i:i + batch]), verbose=0))
    X = np.concatenate(feats).astype("float32")
    np.savez_compressed(cache, X=X, paths=np.array(paths))
    print(f"    embeddings: {X.shape} cached")
    return X


def pixel_features(paths, size=32):
    """Baseline arm: downsampled greyscale pixels. No transfer learning."""
    from tensorflow.keras.preprocessing.image import img_to_array, load_img

    X = np.zeros((len(paths), size * size), dtype="float32")
    for i, p in enumerate(paths):
        img = load_img(p, target_size=(size, size), color_mode="grayscale")
        X[i] = img_to_array(img).ravel() / 255.0
    return X


# ----------------------------------------------------------------- the CV ---

def head():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0),
    )


def oof_probabilities(X, y, groups, repeats):
    """
    Out-of-fold probability per image, averaged over `repeats` shuffles of a
    subject-grouped stratified k-fold. Also returns per-repeat AUCs.
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.asarray(y)
    acc = np.zeros(len(y))
    per_repeat = []

    for r in range(repeats):
        probs = np.zeros(len(y))
        skf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + r)
        for tr, te in skf.split(X, y, groups):
            assert set(groups[tr]).isdisjoint(set(groups[te])), "subject leak in fold"
            model = head()
            model.fit(X[tr], y[tr])
            probs[te] = model.predict_proba(X[te])[:, 1]
        acc += probs
        per_repeat.append(roc_auc_score(y, probs))

    return acc / repeats, per_repeat


def to_subject(groups, y, probs):
    """Collapse image predictions to one prediction per subject (mean prob)."""
    subs = sorted(set(groups))
    y = np.asarray(y)
    s_y = np.array([int(y[groups == s][0]) for s in subs])
    s_p = np.array([float(probs[groups == s].mean()) for s in subs])
    return subs, s_y, s_p


def score(name, y_true, prob, out, n_boot, thr=0.5):
    y_true = np.asarray(y_true)
    pred = (prob >= thr).astype(int)
    n = len(y_true)
    k = int((pred == y_true).sum())

    tp = int(((pred == 1) & (y_true == 1)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())

    acc_ci = proportion_ci(k, n)
    sens_ci = proportion_ci(tp, tp + fn)
    spec_ci = proportion_ci(tn, tn + fp)
    auc, lo, hi = bootstrap_auc_ci(y_true, prob, n_boot=n_boot)

    out[name] = {
        "n": n, "threshold": thr,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "accuracy": k / n, "accuracy_ci": list(acc_ci),
        "sensitivity": tp / max(tp + fn, 1), "sensitivity_ci": list(sens_ci),
        "specificity": tn / max(tn + fp, 1), "specificity_ci": list(spec_ci),
        "auc": auc, "auc_ci": [lo, hi],
    }

    print(f"\n  {name}  (n={n})")
    print(f"    accuracy    {fmt_pct(k / n, acc_ci)}   [{k}/{n}]")
    print(f"    sensitivity {fmt_pct(tp / max(tp + fn, 1), sens_ci)}   [{tp}/{tp + fn}]")
    print(f"    specificity {fmt_pct(tn / max(tn + fp, 1), spec_ci)}   [{tn}/{tn + fp}]")
    print(f"    AUC         {auc:.3f} (95% CI {lo:.3f}-{hi:.3f})")
    print(f"    confusion   TN={tn} FP={fp} FN={fn} TP={tp}")
    return pred


def plots(tag, y_true, prob, pred):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, roc_auc_score, roc_curve

    os.makedirs(OUT_DIR, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, prob)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc_score(y_true, prob):.3f}")
    ax.plot([0, 1], [0, 1], "--", lw=1, color="grey")
    ax.set_xlabel("1 - specificity"); ax.set_ylabel("Sensitivity")
    ax.set_title(tag); ax.legend(loc="lower right"); fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"roc_{tag}.png"), dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, pred, display_labels=["Healthy", "Parkinson"], ax=ax, colorbar=False
    )
    ax.set_title(tag); fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"cm_{tag}.png"), dpi=300); plt.close(fig)


# ------------------------------------------------------------------ tasks ---

def run_task(task, paths, y, groups, args, results):
    print("\n" + "=" * 70)
    print(f"{task.upper()}  -  subject-grouped {N_SPLITS}-fold CV x{args.repeats}")
    print("=" * 70)
    summarize(f"{task} (deduped)", y)

    subj_lab = {g: lab for g, lab in zip(groups, y)}
    n_h = sum(1 for v in subj_lab.values() if v == 0)
    print(f"    subjects: {len(subj_lab)}  (healthy {n_h}, "
          f"parkinson {len(subj_lab) - n_h})")

    out = {}
    Xe = embeddings(task, paths)
    print("    baseline features: downsampled pixels")
    Xp = pixel_features(paths)

    p_t, rep_t = oof_probabilities(Xe, y, groups, args.repeats)
    p_b, rep_b = oof_probabilities(Xp, y, groups, args.repeats)
    out["per_repeat_auc_image_level"] = {
        "transfer": [round(v, 4) for v in rep_t],
        "baseline": [round(v, 4) for v in rep_b],
    }
    print(f"\n    per-repeat image-level AUC  transfer "
          f"{np.mean(rep_t):.3f} +/- {np.std(rep_t):.3f} | baseline "
          f"{np.mean(rep_b):.3f} +/- {np.std(rep_b):.3f}")

    score(f"{task}_image_level_transfer", y, p_t, out, args.n_boot)

    _subs, sy, sp_t = to_subject(groups, y, p_t)
    _subs, _sy, sp_b = to_subject(groups, y, p_b)

    print("\n  SUBJECT-LEVEL (the numbers for the paper):")
    pred_t = score(f"{task}_subject_level_transfer", sy, sp_t, out, args.n_boot)
    pred_b = score(f"{task}_subject_level_baseline", sy, sp_b, out, args.n_boot)

    mc = mcnemar(pred_t == sy, pred_b == sy)
    out[f"{task}_mcnemar_transfer_vs_baseline"] = mc
    print(f"\n    McNemar transfer vs baseline: {mc['test']}, "
          f"b={mc['b']} c={mc['c']}, p={mc['p']:.4f}")

    plots(f"{task}_subject_level", sy, sp_t, pred_t)
    results[task] = out


def write_summary(results):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    lines = [
        "Subject-grouped repeated cross-validation. All CIs 95%.",
        "Threshold fixed at 0.5; head fit with balanced class weights.",
        "",
    ]
    for task, block in results.items():
        lines.append(f"[{task}]")
        for name, r in block.items():
            if isinstance(r, dict) and "accuracy" in r:
                c = r["confusion"]
                lines.append(
                    f"  {name}: n={r['n']}, "
                    f"accuracy {fmt_pct(r['accuracy'], r['accuracy_ci'])}, "
                    f"sensitivity {fmt_pct(r['sensitivity'], r['sensitivity_ci'])}, "
                    f"specificity {fmt_pct(r['specificity'], r['specificity_ci'])}, "
                    f"AUC {r['auc']:.3f} (95% CI {r['auc_ci'][0]:.3f}-{r['auc_ci'][1]:.3f}); "
                    f"TN={c['tn']} FP={c['fp']} FN={c['fn']} TP={c['tp']}"
                )
            elif isinstance(r, dict) and "p" in r:
                lines.append(f"  {name}: {r['test']}, b={r['b']}, c={r['c']}, p={r['p']:.4f}")
        lines.append("")
    text = "\n".join(lines)
    with open(os.path.join(OUT_DIR, "summary.txt"), "w") as fh:
        fh.write(text)
    print("\n" + "=" * 70)
    print(text)
    print(f"written to {OUT_DIR}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--tasks", default="meander,spiral,wave")
    args = ap.parse_args()

    np.random.seed(SEED)
    results = {}
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    if "meander" in tasks:
        paths, y, groups = list_meander(config.MEANDER_ROOT)
        if paths:
            run_task("meander", paths, y, groups, args, results)
        else:
            print("!! no meander images found")

    roots = [config.ARCH3_ROOT, config.PDHW_ROOT]
    for kind in ("spiral", "wave"):
        if kind in tasks:
            paths, y, groups = list_drawing_all(roots, kind)
            if paths:
                run_task(kind, paths, y, groups, args, results)
            else:
                print(f"!! no {kind} images found")

    if results:
        write_summary(results)


if __name__ == "__main__":
    main()
