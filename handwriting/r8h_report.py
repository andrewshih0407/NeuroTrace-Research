"""Round 8 PART H8: write results_cv/round8_handwriting_summary.txt and round8_handwriting_metrics.json from the
r8h_run.py checkpoints. Refuses to overwrite existing outputs."""
import json
import os
from datetime import date

import r6_common as r6
from r8h_common import CANDIDATES, COHORTS, FUSIONS, METRICS, SUMMARY
from r8h_run import load


def fmt(b):
    ci = b.get("auc_ci", [float("nan")] * 2)
    acc_ci = b["accuracy_ci"]
    c = b["confusion"]
    return (f"acc {b['accuracy']:.3f} [{acc_ci[0]:.3f}, {acc_ci[1]:.3f}] ({c['tp'] + c['tn']}/{b['n']}), "
            f"sens {b['sensitivity']:.3f}, spec {b['specificity']:.3f}, AUC {b['auc']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")


def main():
    for p in (SUMMARY, METRICS):
        if os.path.exists(p):
            raise SystemExit(f"refusing to overwrite {p}")
    h81, h82 = load("h81_zham_fusion"), load("h82_results")
    assert h81 is not None and h82 is not None, "run r8h_run.py first"
    L = ["NeuroTrace Round 8 - PART H8 (handwriting) summary", "=" * 60, "", "PROVENANCE",
         "Rules fixed before running: r8h_common.py docstring (written before any Round 8 number). No earlier",
         "result file was overwritten. Inputs are the Round 7 H7.3 strokes-only out-of-fold probabilities; no",
         "model was refit except the inner-fold threshold search of H8.2. Folds: round-4 StratifiedGroupKFold(5)",
         "x 3, seeds 42-44. Every number below is reported, including worse ones.",
         f"Run on {date.today().isoformat()}.", "",
         "H8.1 ZHAM SPIRAL + WAVE PER-PERSON FUSION (PRIMARY for Zham; Round 7 nested selected model per drawing)",
         f"  linkage check: {h81['linkage']} (same code + same label in both folders; assumption stated in advance)",
         f"  SELECTED fused      {fmt(h81['selected'])}"]
    for k in ("mcnemar_vs_spiral_alone", "mcnemar_vs_wave_alone"):
        L.append(f"    McNemar fused {k[8:]}: {h81['selected'][k]}")
    for c in CANDIDATES:
        L.append(f"  {c:18s}  {fmt(h81[c])}  [not a selection-free estimate]")
    L += ["", "H8.2 NESTED DECISION THRESHOLD (SECONDARY; threshold chosen on inner folds of each outer training fold)"]
    for c in COHORTS:
        b = h82[c]
        L.append(f"  {c:15s} {fmt(b)}")
        L.append(f"      McNemar vs Round 7 selected (threshold 0.5): {b['mcnemar_vs_round7_selected']}")
        L.append(f"      thresholds per fold: {', '.join(f'{t:.2f}' for t in b['thresholds'])}")
    for f in FUSIONS:
        L.append(f"  {f:15s} {fmt(h82[f])}")
    L += ["", "Reading: H8.1 is the pre-stated headline Zham result. H8.2 is secondary.", ""]
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    with open(METRICS, "w", encoding="utf-8") as fh:
        json.dump({"h81_zham_fusion": h81, "h82_nested_threshold": h82}, fh, indent=1, default=r6._default)
    print("\n".join(L))


if __name__ == "__main__":
    main()
