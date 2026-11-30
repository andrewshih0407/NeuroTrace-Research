"""
Dataset listing with two guards the Kaggle notebook was missing.

1) DEDUPLICATION BY FILE CONTENT.
   The notebook globbed both  <root>/spiral/testing/...  and
   <root>/drawings/spiral/testing/...  and additionally treated
   "parkinsons-archive-3" as a separate cohort from
   "parkinsons-dataset-handwriting". Those overlap. That is why the run
   reported byte-identical precision/recall at N=30, N=60 and N=90 -- the same
   30 images counted once, twice and three times. Hashing the bytes and keeping
   the first occurrence makes N honest.

2) SUBJECT IDs FOR HandPD MEANDER.
   HandPD names files <subjectID>-<drawing>.jpg (e.g. 0098-5.jpg), with ~4-6
   drawings per person. Splitting at the image level lets the same hand appear
   in train and test. list_meander() returns groups so GroupShuffleSplit can
   keep every subject on one side of the split.
"""
import glob
import hashlib
import os
import re

import numpy as np

IMG_EXT = (".png", ".jpg", ".jpeg")


def _sha1(path, chunk=1 << 20):
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def dedupe(paths, labels, by_name=True, verbose=True):
    """
    Drop duplicates, keeping first occurrence.

    Pass 1 - byte-identical (SHA-1). Catches the bulk of the mirrored copies.
    Pass 2 - same (label, filename). Needed because at least one file is a
             re-encode of its twin: wave/testing/parkinson/V06PO01.png has a
             different SHA-1 under drawings/ than under the other two roots,
             but it is plainly the same drawing. Without pass 2 the wave test
             set comes out as 31 instead of 30.
    """
    seen_hash, seen_name = set(), set()
    keep_p, keep_y = [], []
    dropped_hash = dropped_name = 0

    for p, y in zip(paths, labels):
        digest = _sha1(p)
        if digest in seen_hash:
            dropped_hash += 1
            continue
        key = (y, os.path.basename(p).lower())
        if by_name and key in seen_name:
            dropped_name += 1
            continue
        seen_hash.add(digest)
        seen_name.add(key)
        keep_p.append(p)
        keep_y.append(y)

    if verbose and (dropped_hash or dropped_name):
        extra = f" (+{dropped_name} by filename)" if dropped_name else ""
        print(f"    deduped: dropped {dropped_hash + dropped_name} duplicate "
              f"image(s){extra}  ({len(paths)} -> {len(keep_p)})")
    return keep_p, np.asarray(keep_y)


def list_folder(folder, label):
    if not os.path.isdir(folder):
        return [], []
    out = [
        p
        for p in sorted(glob.glob(os.path.join(folder, "*")))
        if p.lower().endswith(IMG_EXT)
    ]
    return out, [label] * len(out)


# ---------------------------------------------------------------- meander ---

def meander_subject_id(path):
    """0098-5.jpg -> '0098'. Subject id is the part before the first dash."""
    return os.path.basename(path).split("-")[0]


def list_meander(meander_root):
    """Returns (paths, y, groups) with duplicates removed."""
    paths, y = [], []
    for label, sub in [(0, "MeanderControl"), (1, "MeanderPatients")]:
        p, lab = list_folder(os.path.join(meander_root, sub), label)
        paths += p
        y += lab
    paths, y = dedupe(paths, y)
    groups = np.array([meander_subject_id(p) for p in paths])
    return paths, y, groups


# --------------------------------------------------------- spiral / wave ---

def list_drawing_split(roots, kind, split):
    """
    kind: 'spiral' | 'wave'      split: 'training' | 'testing'

    Walks every candidate root, collects healthy/parkinson folders wherever
    they appear (top level or under drawings/), then dedupes across all of
    them so the same image cannot be counted twice.
    """
    paths, y = [], []
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for prefix in ("", "drawings", os.path.join("Parkinson Dataset", "dataset")):
            base = os.path.join(root, prefix, kind, split) if prefix else os.path.join(root, kind, split)
            for label, name in [(0, "healthy"), (1, "parkinson")]:
                p, lab = list_folder(os.path.join(base, name), label)
                paths += p
                y += lab
    return dedupe(paths, y)


def drawing_subject_id(path, label):
    """
    Spiral/wave filenames encode the participant: V01HE02, V01HE03, V06PO01...
      <participant><class token><drawing #>
    Numbering RESTARTS within each class (healthy V01..V13, parkinson V01..V15),
    so the group key must include the label or two different people collide.

    This matters: in the split shipped with the dataset, 25 of 28 spiral
    subjects appear in BOTH training/ and testing/. Any evaluation using those
    folders as-is is subject-leaky before you write a line of code.
    """
    m = re.match(r"^([A-Za-z]*\d+)", os.path.basename(path))
    prefix = m.group(1) if m else os.path.basename(path)
    return f"{int(label)}_{prefix}"


def list_drawing_all(roots, kind):
    """
    Every deduplicated image for a drawing type, ignoring the dataset's own
    (leaky) training/testing folders, plus subject groups for grouped CV.
    Returns (paths, y, groups).
    """
    paths, y = [], []
    for split in ("training", "testing"):
        p, yy = list_drawing_split(roots, kind, split)
        paths += p
        y += list(yy)
    paths, y = dedupe(paths, y, verbose=False)
    groups = np.array([drawing_subject_id(p, lab) for p, lab in zip(paths, y)])
    return paths, y, groups


def summarize(name, y):
    y = np.asarray(y)
    print(f"    {name:<28} n={len(y):<5} healthy={int((y == 0).sum()):<4} "
          f"parkinson={int((y == 1).sum())}")
