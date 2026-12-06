"""Why is the error high while the predicted marginal is balanced?  Analyse confusion_by_cycle.npy ([cycle, true, pred]).

Per run and cycle we report (numpy/scipy only, no pandas):
  acc          plain accuracy (trace / total)
  perm_acc     accuracy after the BEST one-to-one relabelling of the predicted classes (Hungarian). perm_acc >> acc means the predictions form
               consistent clusters that are mapped to the wrong labels (a 'wrong but structured' labelling); perm_acc ~ acc means no such mapping
  gap          perm_acc - acc
  row_max      mean over true classes of max_p P(pred = p | true)   (how concentrated the prediction of each class is)
  n_modal      number of DISTINCT modal predicted classes over the 10 true classes (10 = every class has its own modal label)
  max_pred     largest predicted-class share (balanced marginal: ~0.1)
  top5_off     share of all errors that sit in the 5 largest off-diagonal cells
  top_pairs    the three largest off-diagonal (true -> pred) cells
Usage:  python scripts/analyze_confusion.py --exp-dir results/confusion_rerun --methods bn_adapt tent_im_lam1 tent_im_sgd_lam1_c1p1
Only runs made after the confusion logging was added have the .npy file. Writes confusion_analysis.csv (+ PNGs of the last cycle if matplotlib exists).
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def cycle_stats(cm: np.ndarray) -> dict:
    """Statistics of ONE confusion matrix cm[true, pred] (counts)."""
    cm = np.asarray(cm, dtype=np.float64)
    k = cm.shape[0]
    total = cm.sum()
    rows = cm.sum(1, keepdims=True)
    rows[rows == 0] = 1.0
    ri, ci = linear_sum_assignment(-cm)
    acc = float(np.trace(cm) / total)
    perm = float(cm[ri, ci].sum() / total)
    off = cm.copy()
    np.fill_diagonal(off, 0.0)
    n_err = off.sum()
    flat = np.argsort(off, axis=None)[::-1][:5]
    top5 = float(off.ravel()[flat].sum() / n_err) if n_err > 0 else 0.0
    pairs = [(CLASSES[i] if k == 10 else str(i), CLASSES[j] if k == 10 else str(j), float(off[i, j] / total))
             for i, j in (np.unravel_index(f, off.shape) for f in flat[:3])]
    return {"acc": acc, "perm_acc": perm, "gap": perm - acc, "row_max": float((cm / rows).max(1).mean()),
            "n_modal": int(len(set(cm.argmax(1).tolist()))), "max_pred": float(cm.sum(0).max() / total),
            "top5_off": top5, "top_pairs": pairs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    a = ap.parse_args()
    exp = Path(a.exp_dir)
    rows: list[dict] = []
    for m in a.methods:
        files = sorted((exp / m).glob("*_seed*/confusion_by_cycle.npy"))
        if not files:
            print(f"{m}: no confusion_by_cycle.npy found (run made before the logging was added?)")
        for f in files:
            seed = int(re.search(r"_seed(\d+)$", f.parent.name).group(1))
            arr = np.load(f)
            print(f"\n{m} seed {seed}  ({f.parent.name}), cycles {arr.shape[0]}, samples per cycle {int(arr[0].sum())}")
            print("cycle   acc  perm_acc    gap  row_max  n_modal  max_pred  top5_off")
            for c in range(arr.shape[0]):
                s = cycle_stats(arr[c])
                rows.append({"method": m, "seed": seed, "cycle": c, **{k: v for k, v in s.items() if k != "top_pairs"},
                             "top_pairs": "; ".join(f"{t}->{p}:{v:.3f}" for t, p, v in s["top_pairs"])})
                print(f"{c:5d} {s['acc']:6.3f} {s['perm_acc']:9.3f} {s['gap']:6.3f} {s['row_max']:8.3f} {s['n_modal']:8d} {s['max_pred']:9.3f} {s['top5_off']:9.3f}")
            last = cycle_stats(arr[-1])
            print("last cycle, largest off-diagonal cells (share of all samples): " + ", ".join(f"{t}->{p} {v:.3f}" for t, p, v in last["top_pairs"]))
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                cm = arr[-1] / np.maximum(arr[-1].sum(1, keepdims=True), 1)
                fig, ax = plt.subplots(figsize=(5.5, 5))
                im = ax.imshow(cm, vmin=0, vmax=1, cmap="viridis")
                ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{m} seed {seed}, last cycle (row-normalised)")
                fig.colorbar(im, ax=ax); fig.tight_layout()
                fig.savefig(exp / f"confusion_{m}_seed{seed}.png", dpi=150); plt.close(fig)
            except Exception as e:  # plotting is optional
                print(f"(no plot: {e})")
    if rows:
        out = exp / "confusion_analysis.csv"
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
