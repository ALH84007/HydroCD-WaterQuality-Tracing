r"""R4: the Liao release case under each of the eight frozen checkpoints.

The four ammonia-nitrogen onsets of the per-variable event definition at sites
1800/1795/1783/1778 (April 2021) are decomposed with each checkpoint by the
published code path, exactly as `expAB/per_variable_events/04_liao_case.py`
does for the baseline: `06.6` forward_sample and
extract_event_ulr_from_precomputed for U/L/R, and
`06.10::compute_event_edge_lag_contrib` for the edge and lag. No training, no
threshold change, no change to any stored file. The baseline run is the gate: it
must reproduce the stored case (1795 on 20 April residual 0.9994; 1783 on 22
April upstream 1.000 on site 1795 at 44 h).

Writes: followup_r4_liao_per_run.csv, followup_r4_liao_edges_per_run.csv
(one row per run per onset per source), followup_r4_liao_log.txt
"""
from __future__ import annotations

import importlib.util
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PV = ROOT / "draft" / "SI" / "data" / "expAB" / "per_variable_events"
SRC610 = ROOT / "0511_ana" / "06_causal_attribution" / "06.10_decompose_high_u_support.py"
SECTIONS = ["1800", "1795", "1783", "1778"]
WINDOW = ("2021-04-01", "2021-05-15")
RUNS = ["baseline", "seed52", "seed62", "seed72", "sparse005", "sparse02", "temp03", "temp07"]

sys.path.insert(0, str(ROOT))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def log(m: str) -> None:
    print(f"[r4] {m}", flush=True)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def read(p, **kw):
    d = pd.read_csv(p, encoding="utf-8-sig", **kw)
    d.columns = [c.lstrip("﻿") for c in d.columns]
    return d


def main() -> None:
    sur = load_module(HERE.parent / "share_uncertainty_robust_runs.py", "sur")
    m066 = sur.load_066_module()
    m610 = load_module(SRC610, "m610")
    metas = {r.run: r for r in sur.discover_runs()}

    pv = read(PV / "01_pv_main_events_class4.csv")
    pv["target_station_id"] = pv.target_station_id.astype(str)
    pv["event_timestamp"] = pd.to_datetime(pv.event_timestamp)
    case0 = pv[(pv.target_station_id.isin(SECTIONS)) & (pv.variable == "NH_N")
               & (pv.event_timestamp >= WINDOW[0]) & (pv.event_timestamp < WINDOW[1])].copy()
    assert len(case0) == 4, len(case0)

    dev = torch.device("cpu")
    per_run, edge_rows = [], []
    for run in RUNS:
        t0 = time.time()
        meta = metas[run]
        config, split_manifest, exp_dir = m066.load_experiment_state(exp_dir=meta.exp_dir)
        dataset = m066.build_full_dataset(config, split_manifest)
        model = m066.load_model(Path(exp_dir), dataset, config, dev)
        station_to_idx = {str(s): i for i, s in enumerate(dataset.station_ids)}
        var_to_idx = {str(v): i for i, v in enumerate(config.target_variables)}
        ts_to_idx = {pd.Timestamp(t): i for i, t in enumerate(dataset.processor.timestamps)}
        station_meta = m610.load_station_meta()
        case = m066.prepare_events(case0.copy(), ts_to_idx, station_to_idx, var_to_idx,
                                   int(dataset.config.t_in))
        for _, row in case.iterrows():
            rec = dict(run=run, station=row.target_station_id,
                       onset=str(row.event_timestamp), eligible=bool(row["eligible"]))
            if not bool(row["eligible"]):
                per_run.append(rec)
                continue
            fw = m066.forward_sample(dataset, int(row["sample_idx"]), model, dev)
            _, batch, payload = fw
            got = m066.extract_event_ulr_from_precomputed(
                row=row, dataset=dataset, batch=batch, outputs=payload["outputs"],
                pieces=payload["pieces"], station_to_idx=station_to_idx,
                var_to_idx=var_to_idx, device=dev)
            rec.update(u_share=got["u_share_pos"], l_share=got["l_share_pos"],
                       r_share=got["r_share_pos"], dominant=got["dominant_source"],
                       u_norm=got["u_norm"])
            r = row.copy()
            for k, v in got.items():
                if k not in ("target_station_id", "variable", "event_timestamp"):
                    r[k] = v
            r["event_id"] = f"pv|{row.target_station_id}|NH_N|{row.event_timestamp}"
            r["history_pos"] = int(dataset.config.t_in) - 1
            ed = m610.compute_event_edge_lag_contrib(
                row=r, dataset=dataset, batch=batch, outputs=payload["outputs"],
                station_to_idx=station_to_idx, var_to_idx=var_to_idx,
                station_meta=station_meta, device=dev)
            top_src = top_lag = top_share = np.nan
            if not ed.empty:
                pos = ed[ed.edge_u_support_norm > 0]
                if len(pos):
                    by_src = pos.groupby("src_id").edge_u_support_norm.sum()
                    top_src = str(by_src.idxmax())
                    top_share = float(by_src.max() / by_src.sum())
                    best = pos[pos.src_id.astype(str) == top_src].sort_values(
                        "edge_u_support_norm", ascending=False).iloc[0]
                    top_lag = float(best.lag_hours)
                for src, g in ed.groupby("src_id"):
                    edge_rows.append(dict(run=run, station=row.target_station_id,
                                          onset=str(row.event_timestamp), src_id=str(src),
                                          edge_u_support=float(g.edge_u_support_norm.sum()),
                                          edge_weight=float(g.edge_weight_norm.sum())))
            rec.update(top_src=top_src, top_lag_hours=top_lag, top_src_share=top_share)
            per_run.append(rec)
        log(f"{run:10s} done in {(time.time() - t0) / 60:.1f} min")
        pd.DataFrame(per_run).to_csv(HERE / "followup_r4_liao_per_run.csv", index=False)
        pd.DataFrame(edge_rows).to_csv(HERE / "followup_r4_liao_edges_per_run.csv", index=False)
        del model, dataset

    R = pd.DataFrame(per_run)
    print(R.to_string(index=False))


if __name__ == "__main__":
    main()
