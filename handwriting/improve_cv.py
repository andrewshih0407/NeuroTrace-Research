"""
Nested cross-validated model search for the handwriting classifiers.

WHAT THIS DOES DIFFERENTLY FROM evaluate_cv.py

  evaluate_cv.py fixes one configuration (frozen EfficientNetV2-B0 + logistic
  head, C=1) and cross-validates it. There is no model selection, so a plain
  repeated grouped k-fold is an honest estimate of that one configuration.

  This script searches over backbones, preprocessing, embedding-time
  augmentation, heads and two-backbone concatenations. The moment you select
  among configurations you need NESTED cross-validation, otherwise the reported
  score is the maximum over a search and is biased upward -- often by several
  points at these sample sizes.

  So:  OUTER loop  StratifiedGroupKFold(5), repeated 3x, subject-grouped.
                   Each outer fold is touched EXACTLY ONCE, to score the
                   configuration chosen without it.
       INNER loop  StratifiedGroupKFold(4) over the outer TRAINING images only.
                   All selection happens here. The selected configuration is
                   then refit on the full outer-training set and applied to the
                   held-out fold.

  The reported number is therefore an estimate of "this search procedure",
  not of any single hand-picked configuration. That is the number a reader can
  expect to reproduce on new subjects, and it is the only kind of number worth
  putting in a paper.

WHAT IS AND IS NOT COMPUTED OUTSIDE THE LOOP

  Outside: the frozen embeddings. Backbone weights are fixed, the preprocessing
  is a per-image deterministic function, no label and no cross-image statistic
  is involved. Caching them globally cannot move information between folds.

  Inside: every fitted object -- StandardScaler, PCA, the classifier -- and the
  entire choice of configuration.

SUBJECT GROUPING

  Unchanged from common/dataio.py, and asserted disjoint on every outer and
  inner split. Meander groups on HandPD subject id; spiral/wave group on the
  participant in the filename with the class token in the key, because the
  numbering restarts per class. The dataset's own training/testing folders are
  never used as a split.

HONESTY NOTES

  - The search space and the protocol were fixed before the outer folds were
    ever scored, and the script was run once end to end. No configuration was
    added, removed or reordered after seeing an outer-fold result.
  - Every configuration evaluated is logged to results_cv/search_log.csv with
    its inner-CV score, so the size of the search is auditable.
  - Two shortcut diagnostics are reported alongside: a geometry-only model
    (original image width/height/aspect/area, no pixels at all) and the frozen
    B0 baseline. If a model barely beats image geometry, that is the story.

OUTPUT
  results_cv/improved_summary.txt
  results_cv/improved_metrics.json
  results_cv/search_log.csv

USAGE
  python extract_features.py        # first, one time, ~2 h on CPU
  python improve_cv.py              # then this
  python improve_cv.py --tasks spiral --repeats 1 --out-dir /tmp/smoke
"""
import argparse
import csv
import json
import os
import time
import warnings
from collections import Counter

import numpy as np

import config
from common import backbones as bb
from common.dataio import list_drawing_all, list_meander
from common.imageprep import PREPROCS, VIEWS
from common.metrics import bootstrap_auc_ci, fmt_pct, mcnemar, proportion_ci

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "results_cv")
SEED = 42
N_OUTER = 5
N_INNER = 4

# ---- the search space, fixed before any outer fold was scored ---------------
BACKBONE_LIST = list(bb.BACKBONES)                       # 7
TTA_CHOICES = (False, True)                              # id view only / mean of 5 views
HEAD_GRID = (
    [("logreg", c) for c in (0.001, 0.01, 0.1, 1.0, 10.0)]
    + [("svm", c) for c in (0.001, 0.01, 0.1, 1.0)]
    + [("mlp", a) for a in (0.01, 1.0)]
)
STAGE_A_HEADS = [("logreg", c) for c in (0.01, 0.1, 1.0)]
TOP_SPECS_FOR_HEAD_SEARCH = 3
TOP_SPECS_FOR_CONCAT = 4
TOP_HEADS_FOR_CONCAT = 3

warnings.filterwarnings("ignore", category=UserWarning)
try:
    from sklearn.exceptions import ConvergenceWarning

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except ImportError:
    pass


# ------------------------------------------------------------- feature bank ---

class FeatureBank:
    """Holds every cached (backbone, preprocess) embedding for one cohort.

    A "spec" is (backbone, preprocess, tta). tta=False takes the identity view;
    tta=True averages the five augmented views, which is a fixed per-image
    operation and so still label-free.
    """

    def __init__(self, task, paths):
        self.task = task
        self.paths = paths
        self._views = {}
        self._mats = {}
        self.available = []
        for backbone in BACKBONE_LIST:
            for prep in PREPROCS:
                if os.path.exists(bb._cache_path(task, backbone, prep)):
                    self.available.append((backbone, prep))
        if not self.available:
            raise RuntimeError(
                f"no cached embeddings for {task!r}; run extract_features.py first")
        self.expected = len(BACKBONE_LIST) * len(PREPROCS)

    def require_full(self):
        """Refuse to run a search over a partially extracted bank.

        A half-filled cache would still 'work' -- it would just search a
        smaller space -- and would silently misreport the size of the search
        in the manuscript. Better to stop."""
        if len(self.available) != self.expected:
            missing = [f"{b}/{p}" for b in BACKBONE_LIST for p in PREPROCS
                       if (b, p) not in self.available]
            raise RuntimeError(
                f"{self.task}: feature bank has {len(self.available)}/"
                f"{self.expected} (backbone, preprocess) pairs. Missing: "
                f"{', '.join(missing)}. Run extract_features.py to completion, "
                f"or pass --allow-partial-bank to search the smaller space "
                f"deliberately.")

    def _load(self, backbone, prep):
        key = (backbone, prep)
        if key not in self._views:
            self._views[key] = bb.extract(self.task, self.paths, backbone, prep,
                                          verbose=False)
        return self._views[key]

    def matrix(self, spec):
        """spec -> (n_images, dim) float32, L2-normalised per row.

        Row-wise L2 normalisation is a per-sample transform (no dataset
        statistics), so it is fold-safe. It matters for the concatenation
        configurations, where a 2048-d ResNet block would otherwise dominate a
        768-d ConvNeXt block purely by norm.
        """
        if spec in self._mats:
            return self._mats[spec]
        backbone, prep, tta = spec
        V = self._load(backbone, prep)
        X = (V.mean(axis=0) if tta else V[0]).astype("float64")
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        X = X.astype("float32")          # 70 specs are held at once; halve the RAM
        self._mats[spec] = X
        return X

    def features(self, cfg):
        specs = cfg["specs"]
        if len(specs) == 1:
            return self.matrix(specs[0])
        return np.hstack([self.matrix(s) for s in specs])

    def specs(self):
        return [(b, p, t) for (b, p) in self.available for t in TTA_CHOICES]


# -------------------------------------------------------------------- heads ---

def build_head(kind, param, seed=SEED):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    if kind == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=param, max_iter=5000, class_weight="balanced"),
        )
    if kind == "svm":
        # LinearSVC has no predict_proba; Platt-scale it on the training fold
        # only (CalibratedClassifierCV refits internally on train sub-folds).
        return make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(
                LinearSVC(C=param, class_weight="balanced", max_iter=20000),
                cv=3, method="sigmoid",
            ),
        )
    if kind == "mlp":
        # PCA keeps the MLP tractable and heavily regularised at n<300. The
        # component count is given as a variance ratio rather than a fixed 32
        # because the subject-level arms train on as few as 16 rows, where 32
        # components do not exist. The ratio is a fixed hyperparameter and PCA
        # is fitted inside the training fold like every other fitted object.
        # MLPClassifier has no class_weight; that is a real limitation on
        # meander (18 healthy / 74 Parkinson) and is noted in the report.
        return make_pipeline(
            StandardScaler(),
            PCA(n_components=0.95, svd_solver="full", random_state=seed),
            MLPClassifier(hidden_layer_sizes=(32,), alpha=param, max_iter=3000,
                          random_state=seed),
        )
    raise KeyError(kind)


def cfg_id(cfg):
    specs = "+".join(f"{b}/{p}/{'tta' if t else 'id'}" for b, p, t in cfg["specs"])
    return f"{specs}|{cfg['head']}@{cfg['param']:g}"


def make_cfg(specs, head, param):
    return {"specs": tuple(specs), "head": head, "param": param}


def complexity(cfg):
    """Pre-specified Occam tie-break: simpler configurations win ties."""
    n_specs = len(cfg["specs"])
    tta = sum(1 for s in cfg["specs"] if s[2])
    head_rank = {"logreg": 0, "svm": 1, "mlp": 2}[cfg["head"]]
    return (n_specs, tta, head_rank)


# ----------------------------------------------------------------- scoring ---

def subject_collapse(groups, y, prob):
    subs = sorted(set(groups))
    y = np.asarray(y)
    s_y = np.array([int(y[groups == s][0]) for s in subs])
    s_p = np.array([float(np.mean(prob[groups == s])) for s in subs])
    return subs, s_y, s_p


def _fit_predict(cfg, X, y, tr, te):
    model = build_head(cfg["head"], cfg["param"])
    model.fit(X[tr], y[tr])
    return model.predict_proba(X[te])[:, 1]


def inner_score(cfg, sliced, y_tr, groups_tr, inner_folds):
    """Pooled inner out-of-fold subject-level AUC.

    `sliced` holds only the outer-TRAINING rows, so there is no way for this
    function to touch the outer fold even by accident.
    """
    from sklearn.metrics import roc_auc_score

    specs = cfg["specs"]
    X = sliced[specs[0]] if len(specs) == 1 else np.hstack([sliced[s] for s in specs])
    oof = np.zeros(len(y_tr))
    for itr, ite in inner_folds:
        oof[ite] = _fit_predict(cfg, X, y_tr, itr, ite)
    _s, sy, sp = subject_collapse(groups_tr, y_tr, oof)
    if len(np.unique(sy)) < 2:
        return float("nan")
    return float(roc_auc_score(sy, sp))


def make_inner_folds(y, groups, tr_idx, seed):
    from sklearn.model_selection import StratifiedGroupKFold

    yt, gt = np.asarray(y)[tr_idx], groups[tr_idx]
    skf = StratifiedGroupKFold(n_splits=N_INNER, shuffle=True, random_state=seed)
    folds = []
    for itr, ite in skf.split(np.zeros((len(yt), 1)), yt, gt):
        assert set(gt[itr]).isdisjoint(set(gt[ite])), "subject leak in INNER fold"
        folds.append((itr, ite))
    return folds


# ------------------------------------------------------------ inner search ---

def select_configuration(bank, y, groups, tr_idx, seed, jobs, log, ctx):
    """Three-stage greedy search, entirely inside the outer training set.

    Stage A  every (backbone, preprocess, tta) spec with three logistic Cs
    Stage B  the best specs against the full head grid
    Stage C  two-backbone concatenations of the best specs

    Greedy rather than exhaustive because the full product is ~10^4
    configurations per fold; the staging is part of the procedure being
    cross-validated, and it never touches the outer fold.
    """
    from joblib import Parallel, delayed

    folds = make_inner_folds(y, groups, tr_idx, seed)
    y_tr, groups_tr = np.asarray(y)[tr_idx], groups[tr_idx]
    specs = bank.specs()
    # Slice once, up front. Every scorer below sees training rows only.
    sliced = {s: bank.matrix(s)[tr_idx] for s in specs}
    scored = {}

    def run(stage, cfgs):
        cfgs = [c for c in cfgs if cfg_id(c) not in scored]
        if not cfgs:
            return
        vals = Parallel(n_jobs=jobs, prefer="threads")(
            delayed(inner_score)(c, sliced, y_tr, groups_tr, folds) for c in cfgs
        )
        for c, v in zip(cfgs, vals):
            scored[cfg_id(c)] = (c, v)
            log.append({**ctx, "stage": stage, "config": cfg_id(c),
                        "backbones": "+".join(s[0] for s in c["specs"]),
                        "preprocs": "+".join(s[1] for s in c["specs"]),
                        "tta": "+".join("tta" if s[2] else "id" for s in c["specs"]),
                        "head": c["head"], "head_param": c["param"],
                        "inner_subject_auc": round(v, 5) if v == v else ""})

    run("A", [make_cfg([s], h, p) for s in specs for h, p in STAGE_A_HEADS])

    def rank(items):
        return sorted(items, key=lambda kv: (-(kv[1][1] if kv[1][1] == kv[1][1] else -1),
                                             complexity(kv[1][0]), kv[0]))

    best_specs, seen = [], set()
    for _k, (c, _v) in rank(scored.items()):
        s = c["specs"][0]
        if s not in seen:
            seen.add(s)
            best_specs.append(s)
        if len(best_specs) >= max(TOP_SPECS_FOR_HEAD_SEARCH, TOP_SPECS_FOR_CONCAT):
            break

    run("B", [make_cfg([s], h, p)
              for s in best_specs[:TOP_SPECS_FOR_HEAD_SEARCH] for h, p in HEAD_GRID])

    top_heads, seen_h = [], set()
    for _k, (c, _v) in rank(scored.items()):
        hp = (c["head"], c["param"])
        if len(c["specs"]) == 1 and hp not in seen_h:
            seen_h.add(hp)
            top_heads.append(hp)
        if len(top_heads) >= TOP_HEADS_FOR_CONCAT:
            break

    pool = best_specs[:TOP_SPECS_FOR_CONCAT]
    pairs = [(a, b) for i, a in enumerate(pool) for b in pool[i + 1:] if a[0] != b[0]]
    run("C", [make_cfg(pr, h, p) for pr in pairs for h, p in top_heads])

    winner, best_auc = rank(scored.items())[0][1]
    for row in log:
        if row.get("config") == cfg_id(winner) and row.get("outer_fold") == ctx["outer_fold"] \
                and row.get("repeat") == ctx["repeat"] and row.get("task") == ctx["task"] \
                and row.get("arm") == ctx["arm"]:
            row["selected"] = 1
    return winner, best_auc, len(scored)


# ------------------------------------------------------------- outer loops ---

def nested_oof(bank, y, groups, repeats, jobs, log, task, arm, verbose=True):
    """Repeated nested CV. Returns image-level OOF probs and bookkeeping."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.asarray(y)
    n = len(y)
    total = np.zeros(n)
    per_repeat, chosen, n_scored = [], [], []

    for r in range(repeats):
        probs = np.zeros(n)
        skf = StratifiedGroupKFold(n_splits=N_OUTER, shuffle=True, random_state=SEED + r)
        for k, (tr, te) in enumerate(skf.split(np.zeros((n, 1)), y, groups)):
            assert set(groups[tr]).isdisjoint(set(groups[te])), "subject leak in OUTER fold"
            t0 = time.time()
            ctx = {"task": task, "arm": arm, "repeat": r, "outer_fold": k,
                   "n_train_images": len(tr),
                   "n_train_subjects": len(set(groups[tr])), "selected": 0}
            cfg, inner_auc, n_cfg = select_configuration(
                bank, y, groups, tr, SEED + 1000 * r + k, jobs, log, ctx)
            X = bank.features(cfg)
            probs[te] = _fit_predict(cfg, X, y, tr, te)
            chosen.append(cfg_id(cfg))
            n_scored.append(n_cfg)
            if verbose:
                print(f"      r{r} fold{k}: {n_cfg} configs, inner AUC {inner_auc:.3f} "
                      f"-> {cfg_id(cfg)}  [{time.time() - t0:.0f}s]", flush=True)
        total += probs
        _s, sy, sp = subject_collapse(groups, y, probs)
        per_repeat.append(float(roc_auc_score(sy, sp)))
        if verbose:
            print(f"    repeat {r}: subject-level AUC {per_repeat[-1]:.3f}", flush=True)

    return total / repeats, per_repeat, chosen, n_scored


def plain_oof(X, y, groups, repeats, head_fn):
    """Repeated grouped CV of ONE fixed configuration -- no selection, so no
    nesting needed. Used for the frozen-B0 baseline and the geometry probe."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.asarray(y)
    total = np.zeros(len(y))
    per_repeat = []
    for r in range(repeats):
        probs = np.zeros(len(y))
        skf = StratifiedGroupKFold(n_splits=N_OUTER, shuffle=True, random_state=SEED + r)
        for tr, te in skf.split(X, y, groups):
            assert set(groups[tr]).isdisjoint(set(groups[te])), "subject leak in fold"
            m = head_fn()
            m.fit(X[tr], y[tr])
            probs[te] = m.predict_proba(X[te])[:, 1]
        total += probs
        _s, sy, sp = subject_collapse(groups, y, probs)
        per_repeat.append(float(roc_auc_score(sy, sp)))
    return total / repeats, per_repeat


def score_block(y_true, prob, n_boot, thr=0.5):
    y_true = np.asarray(y_true)
    pred = (prob >= thr).astype(int)
    n = len(y_true)
    k = int((pred == y_true).sum())
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    auc, lo, hi = bootstrap_auc_ci(y_true, prob, n_boot=n_boot)
    return pred, {
        "n": n, "threshold": thr,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "accuracy": k / n, "accuracy_ci": list(proportion_ci(k, n)),
        "sensitivity": tp / max(tp + fn, 1),
        "sensitivity_ci": list(proportion_ci(tp, tp + fn)),
        "specificity": tn / max(tn + fp, 1),
        "specificity_ci": list(proportion_ci(tn, tn + fp)),
        "auc": auc, "auc_ci": [lo, hi],
    }


# ------------------------------------------------------------- diagnostics ---

def geometry_features(paths):
    """Original image width/height/aspect/log-area. No pixel content at all."""
    from PIL import Image

    wh = np.array([Image.open(p).size for p in paths], dtype="float64")
    w, h = wh[:, 0], wh[:, 1]
    return np.column_stack([w, h, w / h, np.log(w * h)])


def permutation_null(bank, y, groups, n_perm, jobs, task, log, seed=SEED):
    """Run the WHOLE nested procedure on label-permuted data.

    Labels are permuted across subjects (a subject keeps one label, and the
    class balance is preserved), so any real signal is destroyed while the
    group structure, the search space and the fold construction are untouched.

    A correctly nested protocol must return AUC ~ 0.5 here. If selection were
    leaking outer-fold information, the search would find configurations that
    fit the permuted labels and the null would sit above 0.5. This is the
    check a reviewer should ask for, so it is run and reported rather than
    asserted.
    """
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    subs = sorted(set(groups))
    sub_lab = np.array([int(y[groups == s][0]) for s in subs])
    rng = np.random.default_rng(seed)
    aucs = []
    for i in range(n_perm):
        perm = rng.permutation(sub_lab)
        lut = dict(zip(subs, perm))
        y_p = np.array([lut[g] for g in groups])
        # Logged under task "<task>_PERMUTED" so the audit trail is complete but
        # the permuted evaluations are trivially separable from the real ones.
        p, _rep, _c, _n = nested_oof(bank, y_p, groups, 1, jobs, log,
                                     f"{task}_PERMUTED", f"perm{i}", verbose=False)
        _s, sy, sp = subject_collapse(groups, y_p, p)
        aucs.append(float(roc_auc_score(sy, sp)))
        print(f"      permutation {i + 1}/{n_perm}: subject AUC {aucs[-1]:.3f}",
              flush=True)
    return aucs


def baseline_b0_embeddings(task, paths):
    """The CURRENT pipeline's features, produced by evaluate_cv.py itself, so
    the McNemar comparison is against the real published baseline and not a
    reimplementation of it."""
    import evaluate_cv

    return evaluate_cv.embeddings(task, paths)


def baseline_head():
    import evaluate_cv

    return evaluate_cv.head()


# ------------------------------------------------------------------- tasks ---

def load_task(task):
    if task == "meander":
        return list_meander(config.MEANDER_ROOT)
    return list_drawing_all([config.ARCH3_ROOT, config.PDHW_ROOT], task)


def run_task(task, args, results, log):
    ck = load_checkpoint(args.out_dir, task) if args.resume else None
    if ck is not None:
        results[task] = ck["block"]
        log.extend(ck["log"])
        r = ck["block"]["subject_level_searched"]
        print(f"\n{task.upper()}: loaded from checkpoint "
              f"(acc {r['accuracy'] * 100:.1f}%, AUC {r['auc']:.3f})", flush=True)
        return

    print("\n" + "=" * 74)
    print(f"{task.upper()}  nested CV: outer {N_OUTER}-fold x{args.repeats}, "
          f"inner {N_INNER}-fold")
    print("=" * 74, flush=True)

    log_start = len(log)
    paths, y, groups = load_task(task)
    y = np.asarray(y)
    subj_lab = {}
    for g, l in zip(groups, y):
        subj_lab.setdefault(g, int(l))
    n_h = sum(1 for v in subj_lab.values() if v == 0)
    print(f"  {len(paths)} images, {len(subj_lab)} subjects "
          f"({n_h} healthy / {len(subj_lab) - n_h} Parkinson)", flush=True)

    bank = FeatureBank(task, paths)
    if not args.allow_partial_bank:
        bank.require_full()
    print(f"  feature bank: {len(bank.available)} (backbone, preprocess) pairs "
          f"-> {len(bank.specs())} specs", flush=True)

    print("  searching ...", flush=True)
    p_new, rep_new, chosen, n_scored = nested_oof(
        bank, y, groups, args.repeats, args.jobs, log, task, "single")

    print("  baseline: frozen EfficientNetV2-B0 + logistic C=1 (current pipeline)",
          flush=True)
    Xb = baseline_b0_embeddings(task, paths)
    p_base, rep_base = plain_oof(Xb, y, groups, args.repeats, baseline_head)

    print("  diagnostic: image geometry only (no pixels)", flush=True)
    Xg = geometry_features(paths)
    p_geo, rep_geo = plain_oof(Xg, y, groups, args.repeats, baseline_head)

    subs, sy, sp_new = subject_collapse(groups, y, p_new)
    _s, _sy, sp_base = subject_collapse(groups, y, p_base)
    _s, _sy, sp_geo = subject_collapse(groups, y, p_geo)

    out = {}
    pred_new, out["subject_level_searched"] = score_block(sy, sp_new, args.n_boot)
    pred_base, out["subject_level_baseline_b0"] = score_block(sy, sp_base, args.n_boot)
    pred_geo, out["subject_level_geometry_only"] = score_block(sy, sp_geo, args.n_boot)
    _pi, out["image_level_searched"] = score_block(y, p_new, args.n_boot)

    out["per_repeat_subject_auc"] = {
        "searched": [round(v, 4) for v in rep_new],
        "baseline_b0": [round(v, 4) for v in rep_base],
        "geometry_only": [round(v, 4) for v in rep_geo],
    }
    out["mcnemar_searched_vs_baseline"] = mcnemar(pred_new == sy, pred_base == sy)
    out["selected_configurations"] = Counter(chosen).most_common()
    out["n_configs_scored_per_outer_fold"] = n_scored
    out["n_outer_folds"] = len(chosen)
    out["n_subjects"] = len(sy)
    out["n_images"] = len(y)

    if args.permute and task in args.permute_tasks:
        print(f"  leak check: {args.permute} label permutations through the full "
              f"nested search", flush=True)
        out["permutation_null_subject_auc"] = permutation_null(
            bank, y, groups, args.permute, args.jobs, task, log)

    for label, key in (("searched (nested)", "subject_level_searched"),
                       ("baseline frozen-B0", "subject_level_baseline_b0"),
                       ("geometry only", "subject_level_geometry_only")):
        r = out[key]
        print(f"    {label:20s} acc {fmt_pct(r['accuracy'], r['accuracy_ci'])}  "
              f"AUC {r['auc']:.3f} ({r['auc_ci'][0]:.3f}-{r['auc_ci'][1]:.3f})")
    mc = out["mcnemar_searched_vs_baseline"]
    print(f"    McNemar vs baseline: {mc['test']}, b={mc['b']} c={mc['c']}, p={mc['p']:.4f}",
          flush=True)

    results[task] = out
    save_checkpoint(args.out_dir, task, out, log[log_start:])


# --------------------------------------------------- spiral + wave combined ---

class SubjectBank:
    """Subject-level features: per-participant mean embedding of one or both
    drawing types, concatenated. Combination happens at the SUBJECT level only,
    exactly as required -- no spiral image is ever pooled with a wave image
    inside a feature vector belonging to a different person."""

    def __init__(self, sources, subjects):
        self.sources = sources          # {"spiral": (bank, groups), ...}
        self.subjects = subjects
        self.available = sorted(set.intersection(
            *[set(b.available) for b, _g in sources.values()]))
        self._cache = {}

    def specs(self):
        return [(b, p, t) for (b, p) in self.available for t in TTA_CHOICES]

    def matrix(self, spec):
        if spec in self._cache:
            return self._cache[spec]
        blocks = []
        for _name, (bank, groups) in sorted(self.sources.items()):
            X = bank.matrix(spec)
            M = np.vstack([X[groups == s].mean(axis=0) for s in self.subjects])
            M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-8)
            blocks.append(M)
        out = np.hstack(blocks)
        self._cache[spec] = out
        return out

    def features(self, cfg):
        specs = cfg["specs"]
        if len(specs) == 1:
            return self.matrix(specs[0])
        return np.hstack([self.matrix(s) for s in specs])


def run_multitask(args, results, log):
    ck = load_checkpoint(args.out_dir, "spiral_wave_combined") if args.resume else None
    if ck is not None:
        results["spiral_wave_combined"] = ck["block"]
        log.extend(ck["log"])
        print("\nSPIRAL + WAVE COMBINED: loaded from checkpoint", flush=True)
        return

    log_start = len(log)
    print("\n" + "=" * 74)
    print("SPIRAL + WAVE COMBINED  (subject level, same 28 participants)")
    print("=" * 74, flush=True)

    banks, groups_by, labels = {}, {}, {}
    for kind in ("spiral", "wave"):
        paths, y, g = load_task(kind)
        banks[kind] = FeatureBank(kind, paths)
        if not args.allow_partial_bank:
            banks[kind].require_full()
        groups_by[kind] = g
        labels[kind] = {gg: int(ll) for gg, ll in zip(g, np.asarray(y))}

    subjects = sorted(set(groups_by["spiral"]))
    if set(groups_by["wave"]) != set(subjects):
        print("  !! spiral and wave participant keys differ; skipping combined arm")
        return
    if any(labels["spiral"][s] != labels["wave"][s] for s in subjects):
        print("  !! label mismatch between spiral and wave; skipping combined arm")
        return

    sy = np.array([labels["spiral"][s] for s in subjects])
    sg = np.array(subjects)
    print(f"  {len(subjects)} participants "
          f"({int((sy == 0).sum())} healthy / {int((sy == 1).sum())} Parkinson)",
          flush=True)

    block, preds = {}, {}
    for arm, srcs in (("spiral_only", ("spiral",)),
                      ("wave_only", ("wave",)),
                      ("spiral_plus_wave", ("spiral", "wave"))):
        sources = {k: (banks[k], groups_by[k]) for k in srcs}
        sbank = SubjectBank(sources, subjects)
        print(f"  arm {arm}: searching ...", flush=True)
        p, rep, chosen, n_scored = nested_oof(
            sbank, sy, sg, args.repeats, args.jobs, log, "spiral_wave", arm)
        pred, sc = score_block(sy, p, args.n_boot)
        preds[arm] = pred
        block[arm] = {
            **sc,
            "per_repeat_subject_auc": [round(v, 4) for v in rep],
            "selected_configurations": Counter(chosen).most_common(5),
            "n_configs_scored_per_outer_fold": n_scored,
        }
        print(f"    {arm:18s} acc {fmt_pct(sc['accuracy'], sc['accuracy_ci'])}  "
              f"AUC {sc['auc']:.3f} ({sc['auc_ci'][0]:.3f}-{sc['auc_ci'][1]:.3f})",
              flush=True)

    # Does using both drawings beat either alone? Same 28 participants, so
    # McNemar is the right paired test.
    for arm in ("spiral_only", "wave_only"):
        mc = mcnemar(preds["spiral_plus_wave"] == sy, preds[arm] == sy)
        block[f"mcnemar_combined_vs_{arm}"] = mc
        print(f"    McNemar combined vs {arm}: {mc['test']}, "
              f"b={mc['b']} c={mc['c']}, p={mc['p']:.4f}", flush=True)

    block["_note"] = ("Combination is at the subject level: the per-participant "
                      "mean spiral embedding and mean wave embedding are "
                      "concatenated. Folds are participant-disjoint by "
                      "construction (one row per participant).")
    block["n_subjects"] = len(subjects)
    results["spiral_wave_combined"] = block
    save_checkpoint(args.out_dir, "spiral_wave_combined", block, log[log_start:])


# -------------------------------------------------------------- checkpoints ---
# Each task's results and log rows are written as soon as that task finishes,
# so an interrupted run resumes instead of starting over. The search is
# deterministic (fixed seeds, fold construction independent of which tasks are
# run), so a resumed run produces exactly the same numbers as an unbroken one.

def _ckpt(out_dir, name):
    return os.path.join(out_dir, "_partial", f"{name}.json")


def save_checkpoint(out_dir, name, block, log_rows):
    path = _ckpt(out_dir, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"block": block, "log": log_rows}, fh, default=str)
    os.replace(tmp, path)                     # atomic: never a half-written file
    print(f"  checkpoint -> {path}", flush=True)


def load_checkpoint(out_dir, name):
    path = _ckpt(out_dir, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ------------------------------------------------------------------ report ---

def write_search_log(log, out_dir):
    path = os.path.join(out_dir, "search_log.csv")
    cols = ["task", "arm", "repeat", "outer_fold", "stage", "config", "backbones",
            "preprocs", "tta", "head", "head_param", "n_train_images",
            "n_train_subjects", "inner_subject_auc", "selected"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for row in log:
            w.writerow(row)
    return path, len(log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="meander,spiral,wave")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--no-multitask", action="store_true")
    ap.add_argument("--permute", type=int, default=0,
                    help="label-permutation leak check: this many permuted runs")
    ap.add_argument("--permute-tasks", default="spiral,wave")
    ap.add_argument("--allow-partial-bank", action="store_true",
                    help="search even if extract_features.py has not finished")
    ap.add_argument("--no-resume", dest="resume", action="store_false",
                    help="ignore per-task checkpoints and recompute everything")
    ap.set_defaults(resume=True)
    args = ap.parse_args()
    args.permute_tasks = {t.strip() for t in args.permute_tasks.split(",") if t.strip()}

    os.makedirs(args.out_dir, exist_ok=True)
    np.random.seed(SEED)
    t0 = time.time()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    results, log = {}, []
    for task in tasks:
        run_task(task, args, results, log)

    if not args.no_multitask and {"spiral", "wave"} <= set(tasks):
        run_multitask(args, results, log)

    path, n_rows = write_search_log(log, args.out_dir)
    print(f"\nsearch log: {n_rows} rows -> {path}")

    results["_meta"] = {
        "repeats": args.repeats, "n_outer": N_OUTER, "n_inner": N_INNER,
        "seed": SEED, "n_boot": args.n_boot,
        "backbones": BACKBONE_LIST, "preprocs": list(PREPROCS), "views": list(VIEWS),
        "head_grid": [f"{h}@{p:g}" for h, p in HEAD_GRID],
        "search_log_rows": n_rows,
        "runtime_min": round((time.time() - t0) / 60, 1),
    }
    with open(os.path.join(args.out_dir, "improved_metrics.json"), "w",
              encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)

    from report import write_report

    write_report(results, log, args)
    print(f"\ntotal runtime {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
