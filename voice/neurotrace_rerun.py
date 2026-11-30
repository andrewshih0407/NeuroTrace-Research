# =============================================================================
# NeuroTrace re-analysis: subject-level evaluation, duplicate check, baselines
# Run in a Kaggle notebook (GPU on) with these datasets attached, as before:
#   speakers-with-parkinsons-and-parkinsonism, 927-found-datasets,
#   voice-samples-for-patients-with-parkinsons-and-hc, meander-handpd-zip
# Paste this whole file into ONE cell and run it. It prints a block between
#   ===== RESULTS JSON START ===== and ===== RESULTS JSON END =====
# Copy that block back to Claude. It also saves /kaggle/working/neurotrace_rerun_results.json
# Runtime: about 10 min (voice) + 20-30 min (meander CNN) on a Kaggle GPU.
# =============================================================================
import os, re, json, hashlib, random, warnings
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import librosa
from tqdm.auto import tqdm
from scipy.stats import binomtest
from sklearn.model_selection import (StratifiedGroupKFold, StratifiedKFold, GroupKFold,
                                     GroupShuffleSplit, GridSearchCV)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, precision_recall_fscore_support

warnings.filterwarnings("ignore")
SEED = 42
N_REPEATS = 5            # repeated 5-fold subject-level CV
RUN_MEANDER = True       # set False to skip the CNN part
RESULTS = {"notes": []}

# -----------------------------------------------------------------------------
# 1. Feature extractor: identical to the final version in the voice notebook
# -----------------------------------------------------------------------------
def extract_features_for_file(path_str):
    path_str = str(path_str)
    try:
        y, sr = librosa.load(path_str, sr=None, mono=True)
    except Exception:
        return None
    dur = len(y) / float(sr)
    if dur < 1.0:
        return None
    if "ReadText" in path_str.replace("\\", "/"):
        y = y[min(len(y), int(33.0 * sr)):]
        if len(y) / float(sr) < 1.0:
            return None
    feats = [len(y) / float(sr)]
    try:
        rms = librosa.feature.rms(y=y)[0]; feats += [rms.mean(), rms.std()]
    except Exception:
        feats += [0.0, 0.0]
    try:
        z = librosa.feature.zero_crossing_rate(y)[0]; feats += [z.mean(), z.std()]
    except Exception:
        feats += [0.0, 0.0]
    try:
        f0 = librosa.yin(y, fmin=50, fmax=500, sr=sr); feats += [np.nanmean(f0), np.nanstd(f0)]
    except Exception:
        feats += [0.0, 0.0]
    try:
        m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13); feats += m.mean(axis=1).tolist() + m.std(axis=1).tolist()
    except Exception:
        feats += [0.0] * 26
    return feats  # 33 real features (the notebook padded 3 zeros to reach 36; zeros carry no information)

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# -----------------------------------------------------------------------------
# 2. Subject-ID parsing (prints examples so the grouping can be checked)
# -----------------------------------------------------------------------------
def sid_vowel(name):
    m = re.match(r"^(HC|PD|PSP|MSA)\s*0*(\d+)", name.upper())
    return f"{m.group(1)}{int(m.group(2))}" if m else None

def sid_ahh(name):
    # figshare set: AH_064F_<uuid>.wav  -> 064F ; otherwise first alphanumeric token containing a digit
    m = re.match(r"^A+H?_([0-9A-Za-z]+)_", name)
    if m:
        return m.group(1).upper()
    toks = re.split(r"[_\-\s\.]", name)
    for t in toks:
        if re.search(r"\d", t):
            return t.upper()
    return None

def sid_kcl(name):
    m = re.match(r"^(ID\d+)", name, re.I)
    return m.group(1).upper() if m else None

def build(file_label_pairs, sid_fn, task):
    rows, dup_hashes = [], {}
    n_dup = 0
    for p, lab in tqdm(file_label_pairs, desc=f"features {task}"):
        h = md5(p)
        if h in dup_hashes:
            n_dup += 1
            continue
        dup_hashes[h] = str(p)
        f = extract_features_for_file(p)
        if f is None:
            continue
        sid = sid_fn(Path(p).name)
        rows.append({"path": str(p), "label": lab, "subject": f"{lab}_{sid}" if sid else None, **{f"f{i}": v for i, v in enumerate(f)}})
    df = pd.DataFrame(rows)
    info = {"files_listed": len(file_label_pairs), "exact_duplicate_files_removed": n_dup,
            "recordings_used": int(len(df)), "missing_subject_id": int(df["subject"].isna().sum()),
            "subjects": int(df["subject"].nunique()), "label_counts": df["label"].value_counts().to_dict(),
            "example_files": [Path(x).name for x in df["path"].head(4)],
            "example_subject_ids": df["subject"].head(4).tolist()}
    print(task, json.dumps(info, indent=1, default=str))
    return df, info

# -----------------------------------------------------------------------------
# 3. Evaluation: repeated stratified-group 5-fold CV, nested grid search by subject
# -----------------------------------------------------------------------------
def make_models(n_classes):
    return {
        "SVM_RBF": (Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="rbf", probability=True, random_state=SEED))]),
                    {"clf__C": [0.3, 1, 3, 10, 30], "clf__gamma": ["scale", 0.3, 0.1, 0.03, 0.01]}),
        "LogReg": (Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=5000))]),
                   {"clf__C": [0.01, 0.1, 1, 10]}),
        "Majority": (DummyClassifier(strategy="most_frequent"), None),
    }

def subject_aggregate(subj, y, proba, classes):
    d = defaultdict(list)
    for s, yy, pp in zip(subj, y, proba):
        d[s].append((yy, pp))
    ys, ps = [], []
    for s, lst in d.items():
        ys.append(Counter([a for a, _ in lst]).most_common(1)[0][0])
        ps.append(np.mean([b for _, b in lst], axis=0))
    ps = np.array(ps)
    return np.array(ys), ps, classes[np.argmax(ps, axis=1)]

def evaluate(df, task, leaky_compare=True):
    df = df.dropna(subset=["subject"]).reset_index(drop=True)
    feats = [c for c in df.columns if re.fullmatch(r"f\d+", c)]
    X = df[feats].values.astype(float); y = df["label"].values; g = df["subject"].values
    classes = np.array(sorted(np.unique(y)))
    out = {"n_recordings": int(len(y)), "n_subjects": int(len(np.unique(g))),
           "subjects_per_class": df.groupby("label")["subject"].nunique().to_dict()}
    for name, (est, grid) in make_models(len(classes)).items():
        rec_accs, subj_accs, subj_aucs = [], [], []
        pooled_cm = None
        for r in range(N_REPEATS):
            outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + r)
            all_s, all_y, all_p = [], [], []
            rec_correct = 0
            for tr, te in outer.split(X, y, g):
                if grid is None:
                    model = est.fit(X[tr], y[tr])
                else:
                    inner = GroupKFold(n_splits=min(5, len(np.unique(g[tr]))))
                    gs = GridSearchCV(est, grid, cv=inner, scoring="accuracy", n_jobs=-1)
                    gs.fit(X[tr], y[tr], groups=g[tr]); model = gs.best_estimator_
                proba = model.predict_proba(X[te])
                # align probability columns to global class order
                P = np.zeros((len(te), len(classes)))
                for j, c in enumerate(model.classes_):
                    P[:, list(classes).index(c)] = proba[:, j]
                rec_correct += int((classes[P.argmax(1)] == y[te]).sum())
                all_s += list(g[te]); all_y += list(y[te]); all_p += list(P)
            rec_accs.append(rec_correct / len(y))
            ys, ps, yp = subject_aggregate(all_s, all_y, all_p, classes)
            subj_accs.append(accuracy_score(ys, yp))
            if len(classes) == 2:
                try:
                    subj_aucs.append(roc_auc_score((ys == classes[1]).astype(int), ps[:, 1]))
                except Exception:
                    pass
            if r == 0:
                pooled_cm = confusion_matrix(ys, yp, labels=classes).tolist()
                n_subj = len(ys); k_subj = int((ys == yp).sum())
                chance = 1.0 / len(classes)
                majority = Counter(ys).most_common(1)[0][1] / n_subj
                p_chance = binomtest(k_subj, n_subj, chance, alternative="greater").pvalue
                p_major = binomtest(k_subj, n_subj, majority, alternative="greater").pvalue
                if len(classes) == 2:
                    pos = classes[1]
                    pr, rc, f1, _ = precision_recall_fscore_support((ys == pos).astype(int), (yp == pos).astype(int), average="binary", zero_division=0)
        out[name] = {
            "recording_acc_mean": round(float(np.mean(rec_accs)), 4), "recording_acc_sd": round(float(np.std(rec_accs)), 4),
            "subject_acc_mean": round(float(np.mean(subj_accs)), 4), "subject_acc_sd": round(float(np.std(subj_accs)), 4),
            "subject_auc_mean": round(float(np.mean(subj_aucs)), 4) if subj_aucs else None,
            "repeat1_subject_correct": f"{k_subj}/{n_subj}", "repeat1_subject_confusion_rows_true_cols_pred": pooled_cm,
            "class_order": classes.tolist(), "binom_p_vs_chance": float(p_chance),
            "binom_p_vs_majority": float(p_major), "majority_rate": round(float(majority), 4),
        }
        if len(classes) == 2:
            out[name].update({"repeat1_pos_precision": round(float(pr), 4), "repeat1_pos_recall": round(float(rc), 4), "repeat1_pos_f1": round(float(f1), 4)})
        print(task, name, {k: v for k, v in out[name].items() if "confusion" not in k})
    if leaky_compare:
        # What the original notebook did: record-level stratified split, ignoring subjects
        est, grid = make_models(len(classes))["SVM_RBF"]
        accs = []
        for r in range(N_REPEATS):
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + r); c = 0
            for tr, te in skf.split(X, y):
                gs = GridSearchCV(est, grid, cv=5, scoring="accuracy", n_jobs=-1).fit(X[tr], y[tr])
                c += int((gs.predict(X[te]) == y[te]).sum())
            accs.append(c / len(y))
        out["SVM_RBF_recording_level_split_LEAKY"] = {"acc_mean": round(float(np.mean(accs)), 4), "acc_sd": round(float(np.std(accs)), 4)}
        print(task, "LEAKY record-level split SVM:", out["SVM_RBF_recording_level_split_LEAKY"])
    return out

# -----------------------------------------------------------------------------
# 4. Voice tasks
# -----------------------------------------------------------------------------
VOW = Path("/kaggle/input/speakers-with-parkinsons-and-parkinsonism/records/records")
def vowel_label(n):
    n = n.upper()
    for k in ("HC", "PSP", "MSA", "PD"):
        if n.startswith(k):
            return k
    for k in ("HC", "PSP", "MSA", "PD"):
        if k in n:
            return k
    return None

vow_pairs = [(p, vowel_label(p.name)) for p in sorted(VOW.glob("*.wav"))]
vow_pairs = [(p, l) for p, l in vow_pairs if l]
df_v4, RESULTS["data_vowels_4class"] = build(vow_pairs, sid_vowel, "vowels_4class")
RESULTS["vowels_4class"] = evaluate(df_v4, "vowels_4class")

# Reproduce the paper's single split (GroupShuffleSplit 0.2, seed 42) to check the 17/17 claim
d = df_v4.dropna(subset=["subject"]).reset_index(drop=True)
F = [c for c in d.columns if re.fullmatch(r"f\d+", c)]
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr, te = next(gss.split(d[F], d["label"], d["subject"]))
est, grid = make_models(4)["SVM_RBF"]
gs = GridSearchCV(est, grid, cv=GroupKFold(n_splits=5), n_jobs=-1).fit(d[F].values[tr], d["label"].values[tr], groups=d["subject"].values[tr])
P = gs.predict_proba(d[F].values[te]); cls = gs.best_estimator_.classes_
ys, ps, yp = subject_aggregate(d["subject"].values[te], d["label"].values[te], list(P), np.array(cls))
RESULTS["vowels_4class_single_group_split_seed42"] = {
    "test_subjects": int(len(ys)), "test_recordings": int(len(te)),
    "recording_acc": round(float(accuracy_score(d["label"].values[te], np.array(cls)[P.argmax(1)])), 4),
    "subject_correct": f"{int((ys == yp).sum())}/{len(ys)}", "best_params": gs.best_params_}
print("single split check:", RESULTS["vowels_4class_single_group_split_seed42"])

df_vb = df_v4[df_v4["label"].isin(["PD", "HC"])].reset_index(drop=True)
RESULTS["vowels_PD_vs_HC"] = evaluate(df_vb, "vowels_PD_vs_HC")

AHH = [("/kaggle/input/927-found-datasets/HC_AH/HC_AH", "HC"), ("/kaggle/input/927-found-datasets/PD_AH/PD_AH", "PD"),
       ("/kaggle/input/voice-samples-for-patients-with-parkinsons-and-hc/HC_AH/HC_AH", "HC"),
       ("/kaggle/input/voice-samples-for-patients-with-parkinsons-and-hc/PD_AH/PD_AH", "PD")]
ahh_pairs = [(p, lab) for root, lab in AHH for p in sorted(Path(root).glob("*.wav"))]
df_ahh, RESULTS["data_ahh"] = build(ahh_pairs, sid_ahh, "ahh")
RESULTS["ahh_PD_vs_HC"] = evaluate(df_ahh, "ahh_PD_vs_HC")

KCL = "/kaggle/input/927-found-datasets/2867216/26_29_09_2017_KCL/26-29_09_2017_KCL"
TXT = [(f"{KCL}/ReadText/HC", "HC"), (f"{KCL}/ReadText/PD", "PD"),
       (f"{KCL}/SpontaneousDialogue/HC", "HC"), (f"{KCL}/SpontaneousDialogue/PD", "PD")]
txt_pairs = [(p, lab) for root, lab in TXT for p in sorted(Path(root).glob("*.wav"))]
df_txt, RESULTS["data_text"] = build(txt_pairs, sid_kcl, "text")
RESULTS["text_PD_vs_HC"] = evaluate(df_txt, "text_PD_vs_HC")

# -----------------------------------------------------------------------------
# 5. Meander (HandPD): image-level vs subject-level 5-fold CV with the same CNN
# -----------------------------------------------------------------------------
if RUN_MEANDER:
    import tensorflow as tf
    from tensorflow.keras import layers, models, optimizers, callbacks
    from tensorflow.keras.applications import EfficientNetV2B0
    from tensorflow.keras.applications.efficientnet_v2 import preprocess_input
    from tensorflow.keras.preprocessing.image import load_img, img_to_array
    random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
    ROOT = "/kaggle/input/meander-handpd-zip"
    def find_dir(name):
        for dp, dn, fn in os.walk(ROOT):
            if os.path.basename(dp) == name:
                return dp
        return os.path.join(ROOT, name)
    imgs, labs, names = [], [], []
    for sub, lab in (("MeanderControl", 0), ("MeanderPatients", 1)):
        d_ = find_dir(sub)
        for f in sorted(os.listdir(d_)):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                imgs.append(img_to_array(load_img(os.path.join(d_, f), color_mode="rgb", target_size=(224, 224))).astype("float32"))
                labs.append(lab); names.append(f)
    Xm = np.array(imgs); ym = np.array(labs)
    def sid_handpd(n, lab):
        stem = os.path.splitext(n)[0]
        m = re.match(r"^[A-Za-z]+\d*[-_](.+)$", stem)       # e.g. mea1-H1 -> H1 ; mea3-P12 -> P12
        key = m.group(1) if m else re.sub(r"^\D*\d+[-_]?", "", stem)
        return f"{lab}_{key}"
    gm = np.array([sid_handpd(n, l) for n, l in zip(names, ym)])
    RESULTS["data_meander"] = {"images": int(len(ym)), "label_counts": dict(Counter(ym.tolist())),
                               "subjects_parsed": int(len(np.unique(gm))), "example_files": names[:6],
                               "example_subject_ids": gm[:6].tolist()}
    print("meander data:", RESULTS["data_meander"])
    if len(np.unique(gm)) >= len(ym) * 0.9:
        RESULTS["notes"].append("Meander subject IDs could not be parsed from filenames; subject-level CV skipped. Send Claude 10 example filenames.")
    def build_model():
        base = EfficientNetV2B0(include_top=False, weights="imagenet", input_shape=(224, 224, 3)); base.trainable = False
        inp = layers.Input((224, 224, 3)); x = preprocess_input(inp); x = base(x, training=False)
        x = layers.GlobalAveragePooling2D()(x); x = layers.Dropout(0.4)(x)
        x = layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x); x = layers.Dropout(0.4)(x)
        return models.Model(inp, layers.Dense(1, activation="sigmoid")(x)), base
    def train_eval(tr, te, groups_for_val):
        # validation split inside the training fold (grouped when groups are given)
        if groups_for_val is not None:
            gss_ = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
            a, b = next(gss_.split(Xm[tr], ym[tr], groups_for_val[tr]))
        else:
            from sklearn.model_selection import train_test_split
            a, b = train_test_split(np.arange(len(tr)), test_size=0.15, stratify=ym[tr], random_state=SEED)
        itr, iva = tr[a], tr[b]
        cnt = Counter(ym[itr]); cw = {k: len(itr) / (2 * v) for k, v in cnt.items()}
        tf.keras.backend.clear_session(); model, base = build_model()
        model.compile(optimizers.Adam(1e-3), "binary_crossentropy", ["accuracy"])
        es = callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
        model.fit(Xm[itr], ym[itr], validation_data=(Xm[iva], ym[iva]), epochs=6, batch_size=16, class_weight=cw, callbacks=[es], verbose=0)
        base.trainable = True
        for l in base.layers:
            if isinstance(l, layers.BatchNormalization):
                l.trainable = False
        model.compile(optimizers.Adam(1e-5), "binary_crossentropy", ["accuracy"])
        model.fit(Xm[itr], ym[itr], validation_data=(Xm[iva], ym[iva]), epochs=6, batch_size=16, class_weight=cw,
                  callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)], verbose=0)
        p = model.predict(Xm[te], batch_size=16, verbose=0).ravel()
        return p
    for proto in ("image_level_LEAKY", "subject_level"):
        if proto == "subject_level" and len(np.unique(gm)) >= len(ym) * 0.9:
            continue
        splitter = StratifiedKFold(5, shuffle=True, random_state=SEED) if proto.startswith("image") else StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
        probs = np.zeros(len(ym)); fold_acc = []
        split_iter = splitter.split(Xm, ym) if proto.startswith("image") else splitter.split(Xm, ym, gm)
        for k, (tr, te) in enumerate(split_iter):
            p = train_eval(tr, te, None if proto.startswith("image") else gm)
            probs[te] = p; fold_acc.append(accuracy_score(ym[te], (p > 0.5).astype(int)))
            print(proto, "fold", k, "acc", round(fold_acc[-1], 4))
        pred = (probs > 0.5).astype(int); k_ = int((pred == ym).sum()); n_ = len(ym)
        res = {"image_acc_pooled": round(k_ / n_, 4), "fold_acc_mean": round(float(np.mean(fold_acc)), 4),
               "fold_acc_sd": round(float(np.std(fold_acc)), 4), "auc": round(float(roc_auc_score(ym, probs)), 4),
               "confusion_rows_true_cols_pred": confusion_matrix(ym, pred).tolist(),
               "binom_p_vs_majority": float(binomtest(k_, n_, max(np.mean(ym), 1 - np.mean(ym)), alternative="greater").pvalue)}
        if proto == "subject_level":
            ys, ps, yp = subject_aggregate(gm, ym, [np.array([1 - q, q]) for q in probs], np.array([0, 1]))
            res["subject_acc"] = round(float(accuracy_score(ys, yp)), 4); res["subject_correct"] = f"{int((ys == yp).sum())}/{len(ys)}"
        RESULTS[f"meander_{proto}"] = res
        print(proto, res)

json.dump(RESULTS, open("/kaggle/working/neurotrace_rerun_results.json", "w"), indent=1, default=str)
print("===== RESULTS JSON START =====")
print(json.dumps(RESULTS, default=str))
print("===== RESULTS JSON END =====")
