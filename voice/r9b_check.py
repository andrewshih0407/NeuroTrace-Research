"""
NeuroTrace Round 9b: does the frozen KCL model use speech or recording conditions?
Rules frozen 2026-11-30 03:20 (local time), before running. This docstring is the full pre-registration; its
SHA-256 (of this whole file) is written to voice_audit/results/round9b_rules_hash.txt before anything is computed.

=== USER PROMPT (verbatim) ===================================================================================
Pre-registered follow-up to Round 9 E1. Rules written 2026-11-30 before running. Do not change any rule after seeing
a result. Report every number. Nothing is refit on Italian data except the small comparison models of Test 2.

Step 0. Freeze the rules
Create voice_audit/scripts/r9b_check.py. Put this whole prompt in its module docstring with the date and time.
Before computing anything, write the file's SHA-256 to voice_audit/results/round9b_rules_hash.txt.
Outputs: voice_audit/results/round9b_check_summary.txt and round9b_check_metrics.json. Overwrite nothing.

Cohort (identical to Round 9 E1)
Italian reading (B1 + B2), PD vs elderly healthy controls, 16 kHz-native files only, same person ids, same duplicate
handling (Giulia P one copy). Expected 38 persons (17 PD, 21 HC). Stop and report if the count differs.

Test 1: silence-only input to the frozen model
- Load the saved Round 9 frozen E1 model (wav2vec2-base layer 6 + scaler + LR, trained on KCL only). Do not refit.
- For each recording, build a non-speech signal: concatenate the samples OUTSIDE librosa.effects.split(y, top_db=30)
  (exactly the Round 9 silence diagnostic definition).
- Embed it with exactly the Round 9 E1 path (resample to 16 kHz, 1 s windows, layer 6, mean over windows). A
  recording with less than one full 1 s window of non-speech is dropped; report how many recordings and persons
  were dropped per group.
- Person score = mean recording probability. Report AUC with 2000-sample person bootstrap 95% CI and one-sided
  Mann-Whitney p (AUC > 0.5).

Test 2: does the E1 score add beyond reading time and background noise?
Per person, three predictors:
- s = Round 9 E1 person probability on speech, converted to log-odds (clip to [1e-6, 1-1e-6]).
- d = Round 9 E3 reading duration (mean trimmed duration over the person's recordings).
- n = the out-of-fold person probability from the Round 9 silence diagnostic (reading), as log-odds. If those
  per-person values were not saved, recompute them with exactly r9_diag_silence.py (same CV, seeds) and say so.
Standardize each predictor across the 38 persons. Fit unpenalized logistic regressions (statsmodels Logit):
- M0: label ~ d + n
- M1: label ~ d + n + s
Report the likelihood-ratio statistic and p (chi-square, 1 df) for adding s, the coefficient of s with 95%
Wald CI, and both models' in-sample AUC. If either model fails to converge or separates perfectly, refit with
Firth's penalized logistic regression (implement or use firthlogist) and report that instead, saying so.
Also report Spearman correlations of s with n and with d, within PD and within HC separately.

Pre-stated interpretation (print exactly one verdict line per test)
- Test 1: "speech needed" if the silence-only AUC 95% CI includes 0.5; "conditions used" if its lower bound > 0.5;
  "inconclusive" otherwise (upper bound < 0.5 also counts as "speech needed").
- Test 2: "adds beyond time and noise" if LR p < 0.05; otherwise "not shown to add (n = 38)".
- Overall E1 wording, fixed now:
  - speech needed + adds  -> "E1 transfers and uses speech beyond reading speed and recording conditions."
  - speech needed + not shown -> "E1 transfers; with 38 persons it could not be shown to exceed reading speed and
    recording conditions."
  - conditions used -> "E1 transfers but partly through recording conditions."
  - inconclusive -> "E1 transfers; reliance on recording conditions could not be determined."
Print the summary at the end. No other interpretation.
=== END OF USER PROMPT ======================================================================================

AMENDMENTS by Claude (the user allowed changes that benefit the project), fixed before running:
A1 "Load the saved E1 model": Round 9 did not pickle the model. It is rebuilt deterministically exactly as in
   r9_external.py (KCL ReadText only; C by inner GroupKFold(3); lbfgs LR, no randomness). The script STOPS unless
   the rebuilt model reproduces every saved Round 9 E1 person probability (checkpoints/round9/person_probs.json)
   to 1e-9. No Italian data touches the fit.
A2 Embedding path check: the Test 1 embedder is a re-implementation of r7_ssl.embed_model. The script STOPS
   unless it reproduces the stored layer-6 window embeddings of one Italian reading recording to 1e-4.
A3 Silence signals are not re-trimmed (trimming a silence-only signal relative to its own peak would remove part
   of it); otherwise the E1 path is identical (librosa.load sr=None -> resample to 16 kHz -> non-overlapping 1 s
   windows -> wav2vec2-base feature extractor -> hidden state 6 mean over time -> mean over windows).
A4 n is recomputed with the r9_diag_silence.py functions (the per-person values were not saved), and its person
   AUC must equal the saved diagnostic AUC (0.992 reading) to 1e-3, else STOP.
A5 Added secondary Test 1b (mirror of Test 1): the frozen E1 model on SPEECH-ONLY signals (samples INSIDE
   librosa.effects.split(top_db=30), concatenated), same embedding path. Reported with the same statistics. It
   has no verdict line and does not change the pre-stated verdicts.
A6 statsmodels 0.15.0 was added to the venv with every existing package pinned (pip freeze before/after differs
   only by new packages: statsmodels, patsy, formulaic, interface_meta, narwhals). Firth is implemented here
   (Newton-Raphson on the Jeffreys-penalized likelihood); LR test under Firth uses penalized log-likelihoods.
A7 Bootstrap: 2000 person resamples, numpy default_rng(2026); resamples with one class only are redrawn.
USAGE  python r9b_check.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r9_diag_silence as D  # noqa: E402
import r9_external as R  # noqa: E402
from common import CKPT, RESULTS  # noqa: E402
from r7_common import SR_SSL, SSL_LAYERS, SSL_MODELS, WIN_S, json_default  # noqa: E402
from r7_features import rec_key  # noqa: E402
from r7_ssl import SSL_DIR  # noqa: E402

HASH = RESULTS / "round9b_rules_hash.txt"
SUMMARY = RESULTS / "round9b_check_summary.txt"
METRICS = RESULTS / "round9b_check_metrics.json"
N_BOOT = 2000


# ------------------------------------------------------------------ embedding (A2, A3) ---
class Embedder:
    def __init__(self):
        import torch
        from transformers import AutoFeatureExtractor, AutoModel
        self.torch = torch
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fe = AutoFeatureExtractor.from_pretrained(SSL_MODELS["w2v"])
        self.model = AutoModel.from_pretrained(SSL_MODELS["w2v"]).to(self.dev).eval()

    @staticmethod
    def windows16(y, sr):
        import librosa
        n = int(round(WIN_S * sr))
        wins = [y[i * n:(i + 1) * n] for i in range(len(y) // n)]
        return [librosa.resample(w, orig_sr=sr, target_sr=SR_SSL) if sr != SR_SSL else w for w in wins]

    def window_embeddings(self, wins16):
        out = []
        for s in range(0, len(wins16), 32):
            inp = self.fe(wins16[s:s + 32], sampling_rate=SR_SSL, return_tensors="pt", padding=True)
            with self.torch.no_grad():
                hs = self.model(inp["input_values"].to(self.dev), output_hidden_states=True).hidden_states
            out.append(hs[SSL_LAYERS["mid"]].mean(dim=1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 768), np.float32)


def split_signal(path):
    import librosa
    y, sr = librosa.load(path, sr=None, mono=True)
    speech = np.zeros(len(y), bool)
    for a, b in librosa.effects.split(y, top_db=30):
        speech[a:b] = True
    return y[~speech], y[speech], sr


def check_embedder(emb, path):
    import librosa
    from r7_features import windows
    wins, sr = windows(path)
    mine = emb.window_embeddings([librosa.resample(w, orig_sr=sr, target_sr=SR_SSL) if sr != SR_SSL else w
                                  for w in wins])
    stored = np.load(SSL_DIR / f"w2v_{rec_key(path)}.npz")["mid"]
    diff = float(np.max(np.abs(mine - stored)))
    if diff > 1e-4:
        raise SystemExit(f"STOP: embedder does not reproduce stored embeddings (max diff {diff})")
    return diff


# ------------------------------------------------------------------ statistics ---
def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def boot_ci(y, p, seed=2026):
    rng = np.random.default_rng(seed)
    vals = []
    while len(vals) < N_BOOT:
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            vals.append(auc(y[i], p[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def mw_p(y, p):
    from scipy.stats import mannwhitneyu
    return float(mannwhitneyu(p[y == 1], p[y == 0], alternative="greater").pvalue)


def score_block(y, p):
    return {"n_persons": int(len(y)), "n_pd": int(y.sum()), "n_hc": int(len(y) - y.sum()), "auc": auc(y, p),
            "auc_ci": boot_ci(y, p), "mann_whitney_one_sided_p": mw_p(y, p)}


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def firth(X, y, iters=200, tol=1e-10):
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-X @ beta))
        W = mu * (1 - mu)
        info = X.T @ (X * W[:, None])
        inv = np.linalg.inv(info)
        A = X * np.sqrt(W)[:, None]
        h = np.einsum("ij,jk,ik->i", A, inv, A)
        step = inv @ (X.T @ (y - mu + h * (0.5 - mu)))
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    mu = 1 / (1 + np.exp(-X @ beta))
    W = mu * (1 - mu)
    info = X.T @ (X * W[:, None])
    pll = float(np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu)) + 0.5 * np.linalg.slogdet(info)[1])
    se = np.sqrt(np.diag(np.linalg.inv(info)))
    return beta, se, pll, mu


def fit_logit(X, y):
    """statsmodels Logit; returns (method, beta, se, llf, fitted) or None if it fails / separates."""
    import statsmodels.api as sm
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            r = sm.Logit(y, X).fit(disp=0, maxiter=200)
        except Exception:
            return None
    if not r.mle_retvals.get("converged", False):
        return None
    fitted = r.predict(X)
    if np.any(fitted < 1e-8) or np.any(fitted > 1 - 1e-8):
        return None                                         # (quasi-)complete separation
    return "statsmodels Logit (unpenalized)", np.asarray(r.params), np.asarray(r.bse), float(r.llf), fitted


def test2(s, d, n, y):
    from scipy.stats import chi2
    Z = lambda v: (v - v.mean()) / v.std(ddof=0)  # noqa: E731
    one = np.ones(len(y))
    X0 = np.column_stack([one, Z(d), Z(n)])
    X1 = np.column_stack([one, Z(d), Z(n), Z(s)])
    f0, f1 = fit_logit(X0, y), fit_logit(X1, y)
    if f0 is None or f1 is None:
        _b0, _se0, l0, m0 = firth(X0, y)
        b1, se1, l1, m1 = firth(X1, y)
        method = "Firth penalized logistic regression (unpenalized fit failed to converge or separated)"
    else:
        method, _b0, _se0, l0, m0 = f0
        _m, b1, se1, l1, m1 = f1
    lr = 2 * (l1 - l0)
    return {"method": method, "lr_statistic": float(lr), "lr_p_chi2_1df": float(chi2.sf(lr, 1)),
            "coef_s": float(b1[3]), "coef_s_wald_95ci": [float(b1[3] - 1.96 * se1[3]), float(b1[3] + 1.96 * se1[3])],
            "in_sample_auc_M0": auc(y, m0), "in_sample_auc_M1": auc(y, m1)}


def spearman_within(s, other, y):
    from scipy.stats import spearmanr
    out = {}
    for name, cls in (("PD", 1), ("HC", 0)):
        r = spearmanr(s[y == cls], other[y == cls])
        out[name] = {"rho": float(r.statistic), "p": float(r.pvalue), "n": int((y == cls).sum())}
    return out


# ------------------------------------------------------------------ main ---
def person_mean(persons, values, order):
    return np.array([np.mean([v for p, v in zip(persons, values) if p == s]) for s in order])


def main():
    warnings.filterwarnings("ignore")
    for p in (SUMMARY, METRICS):
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    sha_now = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if not HASH.exists():
        HASH.write_text(f"{sha_now}  r9b_check.py  (written {datetime.now().isoformat(timespec='seconds')})\n",
                        encoding="utf-8")
    rules_hash = HASH.read_text(encoding="utf-8").split()[0]
    if rules_hash != sha_now:
        raise SystemExit("STOP: r9b_check.py changed after its rules hash was written")

    rows = R.inventory()
    sel = R.select(rows, "reading", {"PD", "EHC"}, True)
    persons = sorted({r["person"] for r in sel})
    n_pd = sum(p.startswith("PD:") for p in persons)
    if (len(persons), n_pd) != (38, 17):
        raise SystemExit(f"STOP: cohort is {len(persons)} persons ({n_pd} PD), expected 38 (17 PD)")
    y = np.array([int(p.startswith("PD:")) for p in persons])

    # A1 rebuild + reproduce E1
    Xk, yk, gk, ck = R.kcl_training("text_pd_vs_hc")
    model, C, _ = R.fit_frozen(Xk, yk, gk, ck)
    pd_col = list(model.classes_).index("PD")
    Xs, _ys, gs, kept = R.arrays(sel)
    p_rec = model.predict_proba(Xs)[:, pd_col]
    s_prob = person_mean(list(gs), p_rec, persons)
    saved = json.loads((CKPT / "round9" / "person_probs.json").read_text(encoding="utf-8"))
    saved = saved["E1_primary_reading_PD_vs_EHC_16k"]
    spm = dict(zip(saved["persons"], saved["p"]))
    rep_diff = float(max(abs(spm[p] - v) for p, v in zip(persons, s_prob)))
    if rep_diff > 1e-9:
        raise SystemExit(f"STOP: rebuilt E1 model does not reproduce Round 9 E1 (max diff {rep_diff})")
    e1 = score_block(y, s_prob)

    # A2 / Test 1 / Test 1b
    emb = Embedder()
    emb_diff = check_embedder(emb, kept[0]["path"])
    sil_p, sil_g, sp_p, sp_g = [], [], [], []
    dropped = {"PD": {"recordings": 0}, "HC": {"recordings": 0}}
    for r in sel:
        sil, speech, sr = split_signal(r["path"])
        for sig, pl, gl, tag in ((sil, sil_p, sil_g, "sil"), (speech, sp_p, sp_g, "speech")):
            wins16 = emb.windows16(sig, sr)
            if not wins16:
                if tag == "sil":
                    dropped["PD" if r["label"] == "PD" else "HC"]["recordings"] += 1
                continue
            v = emb.window_embeddings(wins16).mean(axis=0, keepdims=True)
            pl.append(float(model.predict_proba(v)[0, pd_col]))
            gl.append(r["person"])
    sil_persons = sorted(set(sil_g))
    for k, pref in (("PD", "PD:"), ("HC", "EHC:")):
        dropped[k]["persons"] = sum(1 for p in persons if p.startswith(pref) and p not in sil_persons)
    t1 = score_block(np.array([int(p.startswith("PD:")) for p in sil_persons]),
                     person_mean(sil_g, sil_p, sil_persons))
    t1["dropped"] = dropped
    sp_persons = sorted(set(sp_g))
    t1b = score_block(np.array([int(p.startswith("PD:")) for p in sp_persons]), person_mean(sp_g, sp_p, sp_persons))
    lo, hi = t1["auc_ci"]
    v1 = "conditions used" if lo > 0.5 else ("speech needed" if (lo <= 0.5 <= hi) or hi < 0.5 else "inconclusive")

    # Test 2 predictors
    dur = np.array([R.trimmed_duration(r["path"]) for r in kept])
    d = person_mean(list(gs), dur, persons)
    feats, keep2 = [], []
    for r in sel:
        f = D.silence_features(r["path"])
        if f is not None:
            feats.append(f)
            keep2.append(r)
    yd = np.array([r["label"] for r in keep2])
    gd = np.array([r["person"] for r in keep2])
    pn = R.internal_cv(np.vstack(feats), yd, gd, fset="VC")
    m_diag, subs_d, _ys_d, ps_d = R.person_eval(gd, yd, pn)
    if abs(m_diag["auc"] - 0.992) > 1e-3:
        raise SystemExit(f"STOP: recomputed silence diagnostic AUC {m_diag['auc']:.4f} != saved 0.992")
    nmap = dict(zip(subs_d, ps_d))
    n = logit(np.array([nmap[p] for p in persons]))
    s = logit(s_prob)
    t2 = test2(s, d, n, y)
    t2["spearman_s_vs_n"] = spearman_within(s, n, y)
    t2["spearman_s_vs_d"] = spearman_within(s, d, y)
    v2 = "adds beyond time and noise" if t2["lr_p_chi2_1df"] < 0.05 else "not shown to add (n = 38)"
    if v1 == "conditions used":
        verdict = "E1 transfers but partly through recording conditions."
    elif v1 == "inconclusive":
        verdict = "E1 transfers; reliance on recording conditions could not be determined."
    elif v2.startswith("adds"):
        verdict = "E1 transfers and uses speech beyond reading speed and recording conditions."
    else:
        verdict = ("E1 transfers; with 38 persons it could not be shown to exceed reading speed and recording "
                   "conditions.")

    def f(b):
        return (f"AUC {b['auc']:.3f} [{b['auc_ci'][0]:.3f}, {b['auc_ci'][1]:.3f}], one-sided Mann-Whitney p "
                f"{b['mann_whitney_one_sided_p']:.4f}, persons {b['n_persons']} ({b['n_pd']} PD / {b['n_hc']} HC)")

    def sw(t):
        return "; ".join(f"{k} rho {v['rho']:.3f} (p {v['p']:.3f}, n {v['n']})" for k, v in t.items())

    L = ["NeuroTrace Round 9b check: does the frozen KCL model use speech or recording conditions?", "=" * 72, "",
         f"Rules: docstring of scripts/r9b_check.py, SHA-256 {rules_hash} (round9b_rules_hash.txt), written before",
         "running. Amendments A1-A7 are in the docstring and were fixed before running.",
         f"Run {datetime.now().isoformat(timespec='seconds')}. Cohort: Italian reading, PD vs elderly HC, 16 kHz-native, "
         "38 persons (17 PD / 21 HC).",
         f"Checks: rebuilt E1 (KCL only, C = {C}) reproduces saved Round 9 E1 person probabilities, max diff "
         f"{rep_diff:.1e}; embedder reproduces stored embeddings, max diff {emb_diff:.1e}; recomputed silence",
         f"diagnostic person AUC {m_diag['auc']:.3f} (saved 0.992). n was recomputed (per-person values were not saved).",
         "", f"E1 on full speech (reference):  {f(e1)}",
         f"TEST 1 silence-only input:      {f(t1)}",
         f"  dropped (< one full 1 s window of non-speech): PD {dropped['PD']}, HC {dropped['HC']}",
         f"  TEST 1 VERDICT: {v1}",
         f"TEST 1b speech-only input (secondary, no verdict): {f(t1b)}", "",
         f"TEST 2 ({t2['method']}): adding s to label ~ d + n: LR {t2['lr_statistic']:.3f}, "
         f"p {t2['lr_p_chi2_1df']:.4f}; coef s {t2['coef_s']:.3f} "
         f"[{t2['coef_s_wald_95ci'][0]:.3f}, {t2['coef_s_wald_95ci'][1]:.3f}]; in-sample AUC M0 "
         f"{t2['in_sample_auc_M0']:.3f}, M1 {t2['in_sample_auc_M1']:.3f}",
         f"  Spearman s vs n: {sw(t2['spearman_s_vs_n'])}",
         f"  Spearman s vs d: {sw(t2['spearman_s_vs_d'])}",
         f"  TEST 2 VERDICT: {v2}", "", f"OVERALL E1 WORDING: {verdict}"]
    text = "\n".join(L) + "\n"
    SUMMARY.write_text(text, encoding="utf-8")
    METRICS.write_text(json.dumps({"rules_sha256": rules_hash, "checks": {"e1_reproduction_max_diff": rep_diff,
                                   "embedder_max_diff": emb_diff, "silence_diag_auc": m_diag["auc"], "C": C},
                                   "e1_full_speech": e1, "test1_silence_only": t1, "test1_verdict": v1,
                                   "test1b_speech_only": t1b, "test2": t2, "test2_verdict": v2,
                                   "overall": verdict}, indent=1, default=json_default), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
