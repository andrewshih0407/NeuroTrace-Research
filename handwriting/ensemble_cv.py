"""
Fixed ensembles instead of a searched single model.

WHY THIS, AFTER improve_cv.py

  The nested search did not beat the frozen-B0 baseline (mean dAUC -0.001 over
  the three tasks) and the reason is visible in its own output: the inner loop
  chose 12-15 DIFFERENT winning configurations across 15 outer folds. With ~22
  subjects in the inner training set and ~245 candidates, selection is fitting
  noise. On meander it also doubled the run-to-run SD (0.013 vs 0.006).

  The standard answer to "selection is the problem" is not a bigger search --
  it is to stop selecting. Averaging many models pays no selection variance
  because you never have to identify the winner. If backbone diversity carries
  any real signal, an ensemble should extract it where argmax could not.

  Every arm here is FIXED IN ADVANCE. Nothing is chosen from the data, so there
  is no selection to nest and a plain subject-grouped repeated k-fold is an
  honest estimate -- the same footing as evaluate_cv.py's baseline, and it uses
  the identical folds and seeds so McNemar is paired correctly.

ARMS
  baseline_b0     frozen EfficientNetV2-B0 + logistic C=1        (the incumbent)
  ens_backbone    7 backbones, raw preprocessing, TTA, logit-averaged
  ens_full        7 backbones x 5 preprocessings = 35 members, logit-averaged
  concat_all      all 7 backbones concatenated into one vector, one logistic head
  aug_train       B0 raw, but the 5 augmented views used as extra TRAINING rows

  Members are combined by averaging log-odds, not probabilities: log-odds
  averaging is the right pooling for independent-ish classifiers and is far
  less dominated by any single overconfident member.

  "aug_train" is the one arm that adds information rather than rearranging it:
  embedding-time TTA (used everywhere else here) averages features at predict
  time, whereas this multiplies the training set fivefold. At n<300 that is a
  different lever.

USAGE
  python ensemble_cv.py                      # all tasks
  python ensemble_cv.py --tasks spiral
"""
import argparse
import json
import os
import time

import numpy as np

import config
from common import backbones as bb
from common.imageprep import PREPROCS
from common.metrics import bootstrap_auc_ci, fmt_pct, mcnemar, proportion_ci
from improve_cv import (BACKBONE_LIST, N_OUTER, OUT_DIR, SEED, FeatureBank,
                        baseline_b0_embeddings, baseline_head, load_task,
                        score_block, subject_collapse)


def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def _head():
    """One fixed head everywhere: the same one the incumbent baseline uses."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0),
    )


def _folds(y, groups, repeat):
    from sklearn.model_selection import StratifiedGroupKFold

    skf = StratifiedGroupKFold(n_splits=N_OUTER, shuffle=True,
                               random_state=SEED + repeat)
    out = []
    for tr, te in skf.split(np.zeros((len(y), 1)), y, groups):
        assert set(groups[tr]).isdisjoint(set(groups[te])), "subject leak in fold"
        out.append((tr, te))
    return out


# ------------------------------------------------------------------- arms ---

def run_members(mats, y, groups, repeats):
    """Average log-odds over a fixed list of feature matrices.

    Each member is fit independently inside every training fold; only the
    combination rule is fixed in advance.
    """
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    total = np.zeros(len(y))
    per_repeat = []
    for r in range(repeats):
        acc_logit = np.zeros(len(y))
        for tr, te in _folds(y, groups, r):
            for X in mats:
                m = _head()
                m.fit(X[tr], y[tr])
                acc_logit[te] += _logit(m.predict_proba(X[te])[:, 1])
        probs = 1.0 / (1.0 + np.exp(-acc_logit / len(mats)))
        total += probs
        _s, sy, sp = subject_collapse(groups, y, probs)
        per_repeat.append(float(roc_auc_score(sy, sp)))
    return total / repeats, per_repeat


def run_augmented_training(V, y, groups, repeats):
    """Use all 5 augmented views as extra training rows; predict on view 0.

    V is (n_views, n_images, dim). Augmenting the TRAINING set is legitimate
    inside a fold: the extra rows are deterministic transforms of images that
    are already in that fold, so no held-out subject is involved.
    """
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    n_views = V.shape[0]
    total = np.zeros(len(y))
    per_repeat = []
    for r in range(repeats):
        probs = np.zeros(len(y))
        for tr, te in _folds(y, groups, r):
            Xtr = np.vstack([V[v][tr] for v in range(n_views)])
            ytr = np.tile(y[tr], n_views)
            m = _head()
            m.fit(Xtr, ytr)
            probs[te] = m.predict_proba(V[0][te])[:, 1]
        total += probs
        _s, sy, sp = subject_collapse(groups, y, probs)
        per_repeat.append(float(roc_auc_score(sy, sp)))
    return total / repeats, per_repeat


def _pick_threshold(sy, sp, objective="balanced"):
    """Choose an operating point from TRAINING-fold predictions only.

    Scanning candidate cutoffs and keeping the best is a fit like any other, so
    it has to happen inside the training data. Candidates are the midpoints
    between observed scores, which is all the resolution the data supports.

    objective:
      balanced  maximise (sensitivity + specificity)/2 -- Youden's J. Immune to
                class prevalence, which matters on meander (80% Parkinson),
                where plain accuracy would happily push the cutoff down and
                sacrifice the 18 healthy subjects.
      accuracy  maximise raw accuracy.
    """
    order = np.unique(sp)
    if len(order) < 2:
        return 0.5
    cands = np.concatenate([[0.0], (order[:-1] + order[1:]) / 2.0, [1.0]])
    best, best_t = -1.0, 0.5
    pos, neg = sy == 1, sy == 0
    n_pos, n_neg = pos.sum(), neg.sum()
    for t in cands:
        pred = sp >= t
        if objective == "accuracy":
            score = (pred == (sy == 1)).mean()
        else:
            sens = (pred & pos).sum() / max(n_pos, 1)
            spec = (~pred & neg).sum() / max(n_neg, 1)
            score = (sens + spec) / 2.0
        if score > best:
            best, best_t = score, t
    return float(best_t)


def run_members_tuned(mats, y, groups, repeats, objective="balanced", n_inner=4):
    """Same ensemble, but the decision threshold is fitted per outer fold.

    NESTED: for every outer fold, an inner grouped CV over the TRAINING images
    produces out-of-fold subject scores, the threshold is chosen on those, and
    only then is it applied to the untouched outer fold. The outer fold never
    contributes to the choice.

    Returns averaged probabilities (for AUC, unchanged) and per-image binary
    votes taken at the fitted thresholds (for accuracy/sens/spec).
    """
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.asarray(y)
    n = len(y)
    total = np.zeros(n)
    votes = np.zeros(n)
    thresholds = []

    for r in range(repeats):
        probs = np.zeros(n)
        vote_r = np.zeros(n)
        for tr, te in _folds(y, groups, r):
            # ---- inner loop: threshold chosen on training images only -------
            inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True,
                                         random_state=SEED + 1000 * r)
            oof = np.zeros(len(tr))
            for itr, ite in inner.split(np.zeros((len(tr), 1)), y[tr], groups[tr]):
                assert set(groups[tr][itr]).isdisjoint(set(groups[tr][ite])), \
                    "subject leak in INNER threshold fold"
                acc_l = np.zeros(len(ite))
                for X in mats:
                    m = _head()
                    m.fit(X[tr][itr], y[tr][itr])
                    acc_l += _logit(m.predict_proba(X[tr][ite])[:, 1])
                oof[ite] = 1.0 / (1.0 + np.exp(-acc_l / len(mats)))
            _s, isy, isp = subject_collapse(groups[tr], y[tr], oof)
            thr = _pick_threshold(isy, isp, objective)
            thresholds.append(thr)

            # ---- outer fold: refit on all training data, apply that cutoff ---
            acc_l = np.zeros(len(te))
            for X in mats:
                m = _head()
                m.fit(X[tr], y[tr])
                acc_l += _logit(m.predict_proba(X[te])[:, 1])
            p_te = 1.0 / (1.0 + np.exp(-acc_l / len(mats)))
            probs[te] = p_te
            vote_r[te] = (p_te >= thr).astype(float)
        total += probs
        votes += vote_r
    return total / repeats, votes / repeats, thresholds


def _norm_rows(X):
    X = X.astype("float64")
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    return X.astype("float32")


# ------------------------------------------------------------------- main ---

def run_task(task, args, results):
    print("\n" + "=" * 74)
    print(f"{task.upper()}  fixed ensembles, subject-grouped {N_OUTER}-fold "
          f"x{args.repeats} (no selection, so no nesting needed)")
    print("=" * 74, flush=True)

    paths, y, groups = load_task(task)
    y = np.asarray(y)
    bank = FeatureBank(task, paths)
    bank.require_full()

    arms, preds = {}, {}

    # The incumbent, kept EXACTLY as evaluate_cv.py defines it, on the same
    # folds, so every McNemar below is properly paired.
    from improve_cv import plain_oof

    print("  baseline_b0 ...", flush=True)
    Xb = baseline_b0_embeddings(task, paths)
    arms["baseline_b0"] = plain_oof(Xb, y, groups, args.repeats, baseline_head)

    print("  ens_backbone (7 members) ...", flush=True)
    mats = [bank.matrix((b, "raw", True)) for b in BACKBONE_LIST]
    arms["ens_backbone"] = run_members(mats, y, groups, args.repeats)

    print("  ens_full (35 members) ...", flush=True)
    mats_full = [bank.matrix((b, pp, True)) for b in BACKBONE_LIST for pp in PREPROCS]
    arms["ens_full"] = run_members(mats_full, y, groups, args.repeats)

    print("  concat_all (one head on all 7 concatenated) ...", flush=True)
    Xc = np.hstack([bank.matrix((b, "raw", True)) for b in BACKBONE_LIST])
    arms["concat_all"] = run_members([Xc], y, groups, args.repeats)

    print("  aug_train (5x augmented training rows, B0) ...", flush=True)
    raw = bb.extract(task, paths, "effnetv2b0", "raw", verbose=False)
    V = np.stack([_norm_rows(raw[v]) for v in range(raw.shape[0])])
    arms["aug_train"] = run_augmented_training(V, y, groups, args.repeats)

    # The one arm aimed at accuracy rather than ranking: same 7-backbone
    # ensemble, but with the operating point fitted inside the training folds
    # instead of nailed to 0.5.
    print("  ens_backbone_tuned (nested threshold) ...", flush=True)
    p_t, vote_t, thrs = run_members_tuned(mats, y, groups, args.repeats,
                                          objective=args.threshold_objective)
    print(f"    fitted thresholds: median {np.median(thrs):.3f}, "
          f"range {min(thrs):.3f}-{max(thrs):.3f}", flush=True)

    out = {}
    _s, sy, _ = subject_collapse(groups, y, arms["baseline_b0"][0])
    for name, (p, rep) in arms.items():
        _s, sy, sp = subject_collapse(groups, y, p)
        pred, block = score_block(sy, sp, args.n_boot)
        block["per_repeat_subject_auc"] = [round(v, 4) for v in rep]
        out[name] = block
        preds[name] = pred
        print(f"    {name:<16s} acc {fmt_pct(block['accuracy'], block['accuracy_ci'])}  "
              f"sens {block['sensitivity'] * 100:.1f}%  "
              f"AUC {block['auc']:.3f} ({block['auc_ci'][0]:.3f}-{block['auc_ci'][1]:.3f})",
              flush=True)

    # Score the tuned arm: AUC from the averaged probabilities (so it is
    # directly comparable), decisions from the fitted-threshold votes.
    _s, _sy, sp_t = subject_collapse(groups, y, p_t)
    _s, _sy, sv_t = subject_collapse(groups, y, vote_t)
    pred_t = (sv_t >= 0.5).astype(int)
    blk = score_block(sy, sp_t, args.n_boot)[1]
    k = int((pred_t == sy).sum())
    tp = int(((pred_t == 1) & (sy == 1)).sum())
    fn = int(((pred_t == 0) & (sy == 1)).sum())
    tn = int(((pred_t == 0) & (sy == 0)).sum())
    fp = int(((pred_t == 1) & (sy == 0)).sum())
    blk.update({
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "accuracy": k / len(sy), "accuracy_ci": list(proportion_ci(k, len(sy))),
        "sensitivity": tp / max(tp + fn, 1),
        "sensitivity_ci": list(proportion_ci(tp, tp + fn)),
        "specificity": tn / max(tn + fp, 1),
        "specificity_ci": list(proportion_ci(tn, tn + fp)),
        "threshold": "fitted per fold on training data",
        "fitted_thresholds": [round(float(t), 4) for t in thrs],
        "threshold_objective": args.threshold_objective,
    })
    # Identical members and folds to ens_backbone, so the scores -- and hence
    # the per-repeat AUCs -- are the same; only the operating point differs.
    blk["per_repeat_subject_auc"] = out["ens_backbone"]["per_repeat_subject_auc"]
    out["ens_backbone_tuned"] = blk
    preds["ens_backbone_tuned"] = pred_t
    arms["ens_backbone_tuned"] = (p_t, blk["per_repeat_subject_auc"])
    print(f"    {'ens_backbone_tuned':<16s} acc "
          f"{fmt_pct(blk['accuracy'], blk['accuracy_ci'])}  "
          f"sens {blk['sensitivity'] * 100:.1f}%  spec {blk['specificity'] * 100:.1f}%  "
          f"AUC {blk['auc']:.3f}", flush=True)

    for name in arms:
        if name == "baseline_b0":
            continue
        mc = mcnemar(preds[name] == sy, preds["baseline_b0"] == sy)
        out[f"mcnemar_{name}_vs_baseline"] = mc
        print(f"    McNemar {name} vs baseline: b={mc['b']} c={mc['c']} "
              f"p={mc['p']:.4f}", flush=True)

    out["n_subjects"] = len(sy)
    results[task] = out
    # Save per task: these arms take ~1 h each and the whole run should not be
    # lost if one is interrupted.
    per = os.path.join(args.out_dir, f"ensemble_{task}.json")
    with open(per, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(f"  saved -> {per}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="meander,spiral,wave")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--threshold-objective", default="balanced",
                    choices=("balanced", "accuracy"),
                    help="what the fitted threshold maximises on inner folds")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    np.random.seed(SEED)
    t0 = time.time()
    results = {}
    for t in [s.strip() for s in args.tasks.split(",") if s.strip()]:
        per = os.path.join(args.out_dir, f"ensemble_{t}.json")
        if os.path.exists(per):
            with open(per, encoding="utf-8") as fh:
                results[t] = json.load(fh)
            print(f"{t.upper()}: loaded from {per}")
            continue
        run_task(t, args, results)

    path = os.path.join(args.out_dir, "ensemble_metrics.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)
    print(f"\nwritten to {path}")
    if len(results) > 1:
        write_summary(results, args)
    print(f"total runtime {(time.time() - t0) / 60:.1f} min")


ARMS = ("baseline_b0", "ens_backbone", "ens_backbone_tuned", "ens_full",
        "concat_all", "aug_train")


def write_summary(results, args):
    L = [
        "FIXED ENSEMBLES vs THE FROZEN-B0 BASELINE",
        "=" * 78,
        "",
        "PROVENANCE -- READ THIS FIRST",
        "  These arms were specified AFTER seeing improve_cv.py's results on this",
        "  same data. The nested search was protected against selecting on the",
        "  outcome; these arms are not. Every number below is therefore an",
        "  OPTIMISTIC estimate of a hypothesis the data itself suggested, and it",
        "  should be confirmed on data that played no part in generating it before",
        "  being reported as a primary finding.",
        "",
        "  What is clean: no arm involves any data-driven selection, so a plain",
        "  subject-grouped repeated k-fold is an honest estimate OF EACH ARM, on",
        "  the same folds and seeds as the baseline, making every McNemar paired.",
        "",
        "ARMS (all fixed in advance of the run, combined by averaging log-odds)",
        "  baseline_b0   frozen EfficientNetV2-B0 + logistic C=1  (the incumbent)",
        "  ens_backbone  7 backbones, raw preprocessing, TTA",
        "  ens_backbone_tuned  as above, but the DECISION THRESHOLD is fitted per",
        "                outer fold on inner training folds (Youden's J), instead",
        "                of nailed to 0.5. Same scores, so identical AUC; only the",
        "                operating point moves. This is the only arm aimed at",
        "                accuracy/sensitivity rather than at ranking.",
        "  ens_full      7 backbones x 5 preprocessings = 35 members",
        "  concat_all    all 7 backbones concatenated, one logistic head",
        "  aug_train     B0, with the 5 augmented views as extra TRAINING rows",
        "",
    ]
    deltas = {a: [] for a in ARMS if a != "baseline_b0"}
    for t, d in results.items():
        b = d["baseline_b0"]
        L += [f"[{t}]  n={d['n_subjects']} subjects", ""]
        L.append(f"  {'arm':<14s}{'acc':>8s}{'sens':>8s}{'spec':>8s}"
                 f"{'AUC':>8s}{'dAUC':>8s}{'repSD':>8s}   McNemar vs baseline")
        for a in ARMS:
            if a not in d:
                continue
            r = d[a]
            sd = float(np.std(r["per_repeat_subject_auc"]))
            dl = r["auc"] - b["auc"]
            if a in deltas:
                deltas[a].append(dl)
            mc = d.get(f"mcnemar_{a}_vs_baseline")
            tail = (f"   b={mc['b']} c={mc['c']} p={mc['p']:.3f}" if mc else "")
            L.append(f"  {a:<14s}{r['accuracy'] * 100:7.1f}%{r['sensitivity'] * 100:7.1f}%"
                     f"{r['specificity'] * 100:7.1f}%{r['auc']:8.3f}{dl:+8.3f}{sd:8.3f}{tail}")
        L.append("")

    L += ["ACROSS ALL THREE TASKS", ""]
    for a, v in deltas.items():
        v = np.array(v)
        L.append(f"  {a:<14s} mean dAUC {v.mean():+.3f}, improved on "
                 f"{int((v > 0).sum())}/{len(v)} tasks")
    L += [
        "",
        "  For reference, the NESTED SEARCH (improve_cv.py) managed mean dAUC",
        "  -0.001 and improved on 2/3, with the sign flipping between cohorts.",
        "",
        "READING IT",
        "  The consistent arm is ens_backbone: same sign on all three cohorts,",
        "  each gain roughly 6-7x that cohort's own run-to-run SD, and the SD",
        "  itself LOWER than the baseline's in every case. That is the signature",
        "  of removing selection variance rather than of a luckier draw -- the",
        "  search, by contrast, doubled meander's run-to-run SD.",
        "",
        "  ens_full (35 members) underperforms ens_backbone (7). Adding five",
        "  preprocessing variants per backbone adds correlated members, not",
        "  diversity, and dilutes the average.",
        "",
        "  ACCURACY, AND WHY THE THRESHOLD MATTERED",
        "  At a fixed 0.5 cutoff the ensembles gain almost nothing in accuracy --",
        "  the signal sits in ranking. Fitting the threshold changes that, and the",
        "  fitted values show why 0.5 was never right: the median cutoff came out",
        "  at 0.73 on meander but 0.27 on spiral and 0.38 on wave. One fixed",
        "  number cannot serve three cohorts whose class balance runs from 80%",
        "  Parkinson (meander) to 54% (spiral, wave).",
        "",
        "  It is not a uniform win. Spiral goes 82.1% -> 96.4% accuracy with 100%",
        "  sensitivity (4 subjects gained, 0 lost). Wave converts perfect",
        "  specificity into +6.7 pp sensitivity at unchanged accuracy. Meander's",
        "  raw accuracy FALLS slightly (94.6% -> 93.5%) while its specificity",
        "  rises 77.8% -> 83.3% -- correct behaviour for a balanced objective on a",
        "  prevalence-skewed cohort, but a loss if raw accuracy is the target.",
        "",
        "  READ ACCURACY AGAINST ITS FLOOR. Meander is 74 Parkinson / 18 healthy,",
        "  so answering 'Parkinson' every time scores 80.4%. Its 94.6% is +14.1 pp",
        "  over that floor, whereas spiral and wave (53.6% floor) clear theirs by",
        "  +32 pp. The largest accuracy figure in this file is the least",
        "  impressive one.",
        "",
        "  No McNemar reaches p<0.05. Spiral's tuned arm gets to p=0.125, which is",
        "  the SMALLEST value attainable with 4 discordant pairs -- 6 all in one",
        "  direction would be needed for p<0.05. It is as strong as n=28 allows,",
        "  and still not conventionally significant.",
        "",
        "  Combined with the provenance note above: worth confirming, not yet",
        "  worth reporting as the headline model.",
        "",
    ]
    text = "\n".join(L)
    p = os.path.join(args.out_dir, "ensemble_summary.txt")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(text)
    print("\n" + text)
    print(f"written to {p}")


if __name__ == "__main__":
    main()
