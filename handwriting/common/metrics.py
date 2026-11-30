"""
The statistics the manuscript actually needs, in one place.

Everything here is the plain textbook definition so a reviewer can re-derive it:
  - Wilson score interval for a proportion (accuracy, sensitivity, specificity)
  - Clopper-Pearson exact interval (used when a cell is 0 or n)
  - Percentile bootstrap CI for AUC
  - McNemar's test (exact binomial when discordants are few, chi-square with
    continuity correction otherwise)
"""
import math

import numpy as np
from sklearn.metrics import roc_auc_score

Z95 = 1.959963984540054


def wilson_ci(k, n, z=Z95):
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z / denom * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half))


def clopper_pearson_ci(k, n, alpha=0.05):
    """Exact binomial interval. Preferred when k == 0 or k == n."""
    from scipy.stats import beta

    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return (float(lo), float(hi))


def proportion_ci(k, n):
    """Wilson normally; exact at the boundaries where Wilson misbehaves."""
    if n and (k == 0 or k == n):
        return clopper_pearson_ci(k, n)
    return wilson_ci(k, n)


def bootstrap_auc_ci(y_true, y_score, n_boot=2000, seed=0):
    """
    Percentile bootstrap CI for AUC, resampling cases with replacement.
    Returns (auc, lo, hi). Draws that end up single-class are skipped.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    point = roc_auc_score(y_true, y_score)

    rng = np.random.default_rng(seed)
    n = len(y_true)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        boots.append(roc_auc_score(y_true[idx], y_score[idx]))
    if not boots:
        return float(point), float("nan"), float("nan")
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def mcnemar(correct_a, correct_b):
    """
    Paired comparison of two classifiers on the SAME cases.

    correct_a / correct_b: boolean arrays, True where that model was right.
    Returns dict with the discordant counts, the statistic and a p-value.
    b = A right & B wrong, c = A wrong & B right.
    """
    a = np.asarray(correct_a, dtype=bool)
    b_arr = np.asarray(correct_b, dtype=bool)
    if a.shape != b_arr.shape:
        raise ValueError("both models must be scored on the same cases")

    b = int(np.sum(a & ~b_arr))
    c = int(np.sum(~a & b_arr))
    n_disc = b + c

    if n_disc == 0:
        return {"b": b, "c": c, "test": "none", "statistic": 0.0, "p": 1.0}

    if n_disc < 25:
        # exact two-sided binomial - the right choice for small samples
        from scipy.stats import binomtest

        p = binomtest(b, n_disc, 0.5).pvalue
        return {"b": b, "c": c, "test": "exact binomial", "statistic": float(b), "p": float(p)}

    from scipy.stats import chi2

    stat = (abs(b - c) - 1) ** 2 / n_disc  # Edwards continuity correction
    return {
        "b": b,
        "c": c,
        "test": "chi-square (continuity corrected)",
        "statistic": float(stat),
        "p": float(chi2.sf(stat, 1)),
    }


def fmt_pct(p, ci=None):
    """0.9324, (0.85, 0.97) -> '93.2% (95% CI 85.0-97.0)'"""
    s = f"{p * 100:.1f}%"
    if ci is not None and not math.isnan(ci[0]):
        s += f" (95% CI {ci[0] * 100:.1f}-{ci[1] * 100:.1f})"
    return s
