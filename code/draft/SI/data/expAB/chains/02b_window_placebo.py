"""Step 2b — POST-HOC placebo windows. NOT pre-registered.

Declared post-hoc: this control was added after the observed counts of `01` were
seen, and it is labelled post-hoc everywhere it is reported. It exists because
the pre-registered null answers "would a predecessor exist by coincidence?" but
not "does the hydrodynamic window do any work?".

The same sections, the same edges, the same onsets, the same criterion — only the
accepted lag band moves:

  admissible  [k_min, 42]      the pre-registered window
  beyond      [43, 85]         past the 168 h ceiling, so no water arrives in time
  too_fast    [0, k_min-1]     faster than the channel allows
  future      [-42, -k_min]    the upstream onset comes AFTER the downstream one

Writes `table_window_placebo.csv`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from chains_lib import (CRITERIA, ChainGraph, LOGS, OUT, WIN_ADMISSIBLE, WIN_BEYOND,
                        WIN_BEYOND_MATCHED, WIN_FUTURE, WIN_TOO_FAST,
                        criterion_mask, depth_counts, load_edges, load_onsets, log)

SPEC = dict(CRITERIA)
# `future` and `beyond_matched` accept exactly as many lags per edge as the
# admissible window does, so their counts are directly comparable to it; `beyond`
# and `too_fast` are not width-matched and are reported only for completeness.
WINDOWS = [("admissible [k_min,42] (pre-registered)", WIN_ADMISSIBLE),
           ("future [-42,-k_min] (post-hoc, width-matched)", WIN_FUTURE),
           ("beyond_matched [43,85-k_min] (post-hoc, width-matched)", WIN_BEYOND_MATCHED),
           ("beyond [43,85] (post-hoc, wider)", WIN_BEYOND),
           ("too_fast [0,k_min-1] (post-hoc, narrower)", WIN_TOO_FAST)]


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    ev = load_onsets()
    edges = load_edges()
    g = ChainGraph(ev, edges)
    steps = ev.step.to_numpy()
    order = g.sort_perm(steps)
    rows = []
    for crit in ("C1_dominant_upstream", "C2_ushare_ge_0.30"):
        nt = criterion_mask(ev, SPEC[crit])
        for label, win in WINDOWS:
            d = g.depths(steps, nt, order=order, window=win)
            c = depth_counts(d, nt)
            c.update({"criterion": crit, "window": label,
                      "mean_window_width_steps": float(np.mean(np.clip(
                          (win[2] * edges.k_min + win[3]) -
                          (win[0] * edges.k_min + win[1]) + 1, 0, None)))})
            rows.append(c)
            log(f"  {crit:22s} {label:42s} >=1 {c['n_depth_ge_1']:6,}  "
                f">=2 {c['n_depth_ge_2']:5,}  p2 {c['p2']:.4f}  "
                f"mean width {c['mean_window_width_steps']:.1f} steps")
    pd.DataFrame(rows).to_csv(OUT / "table_window_placebo.csv", index=False,
                              encoding="utf-8-sig")
    log("02b done")


if __name__ == "__main__":
    main()
