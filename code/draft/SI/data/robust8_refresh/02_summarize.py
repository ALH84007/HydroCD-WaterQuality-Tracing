"""Build the 8-run dispersion tables from the recomputed per-run event files.

Uses the summarisation functions of `share_uncertainty_robust_runs.py`
unchanged (`summarize_one_run_events`, `summarize_one_run_by_group`,
`summarize_one_run_by_variable`, `aggregate_uncertainty_table`,
`build_summary_markdown`), so the output shape matches the existing tables.

Two deliberate deviations, both flagged in ROBUST8_SUMMARY.md:

  * the by-group and by-variable tables are also written unrounded. The
    original `format_numeric(..., pct_cols=[...])` call rounds `point_estimate`
    / `mean_across_runs` / `sd` / `min` / `max` to 2 decimals for those two
    tables, which destroys share values (River upstream share prints as
    `0.04`). The rounded file keeps the old schema; the `_full` file is the
    one to quote from.
  * nothing is winsorised. A per-run z-score against the other seven runs is
    reported so a far-out run is visible.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SI_DATA_DIR = HERE.parent
ROOT = SI_DATA_DIR.parents[2]
sys.path.insert(0, str(ROOT))

EVENT_DIR = HERE / "per_run_events"
OUT = HERE
RUN_ORDER = ["baseline", "seed52", "seed62", "seed72",
             "sparse005", "sparse02", "temp03", "temp07"]

# Sanity gate: the corrected baseline, from writing/17_CHANGELOG_corrections.md
# section 1 and independently reproduced from
# 0511_ana/06_causal_attribution/06.0_main_regime_events_class4_ulr.csv.
GATE = {"mean_u_share": 0.0637, "mean_l_share": 0.5884, "mean_r_share": 0.3479,
        "local_dominant_pct": 65.78, "residual_dominant_pct": 28.38,
        "upstream_dominant_pct": 5.84}
GATE_N_EVENTS = 178696


def load_sur():
    spec = importlib.util.spec_from_file_location(
        "share_uncertainty_robust_runs", SI_DATA_DIR / "share_uncertainty_robust_runs.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["share_uncertainty_robust_runs"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    sur = load_sur()

    per_run_rows, per_group_rows, per_variable_rows = [], [], []
    comparability = []
    missing = []
    for run in RUN_ORDER:
        p = EVENT_DIR / f"events_{run}.parquet"
        j = EVENT_DIR / f"summary_{run}.json"
        if not p.exists():
            missing.append(run)
            continue
        df = pd.read_parquet(p)
        meta = json.loads(j.read_text(encoding="utf-8")) if j.exists() else {}
        s = sur.summarize_one_run_events(df)
        s.update({"run": run,
                  "perturbation_group": str(df["perturbation_group"].iloc[0]),
                  "seed": int(df["seed"].iloc[0]),
                  "gumbel_temperature": float(df["gumbel_temperature"].iloc[0]),
                  "lambda_sparse": float(df["lambda_sparse"].iloc[0])})
        per_run_rows.append(s)

        g = sur.summarize_one_run_by_group(df)
        g["run"] = run
        g["perturbation_group"] = s["perturbation_group"]
        per_group_rows.extend(g.to_dict("records"))

        v = sur.summarize_one_run_by_variable(df)
        v["run"] = run
        v["perturbation_group"] = s["perturbation_group"]
        per_variable_rows.extend(v.to_dict("records"))

        comparability.append({
            "run": run,
            "perturbation_group": s["perturbation_group"],
            "seed": s["seed"],
            "gumbel_temperature": s["gumbel_temperature"],
            "lambda_sparse": s["lambda_sparse"],
            "n_extracted_rows": int(len(df)),
            "n_input_event_rows": meta.get("n_input_event_rows"),
            "n_eligible_event_rows": meta.get("n_eligible_event_rows"),
            "n_sample_groups": meta.get("n_sample_groups"),
            "n_dataset_samples": meta.get("n_dataset_samples"),
            "n_stations": meta.get("n_stations"),
            "n_target_variables": len(meta.get("target_variables", []) or []),
            "delta_0": meta.get("delta_0"),
            "checkpoint_bytes": meta.get("checkpoint_bytes"),
            "uncertain_dominant_pct": meta.get("uncertain_dominant_pct"),
            "verify_model_tensors_bit_identical":
                (meta.get("verify") or {}).get("model_tensors_bit_identical"),
            "verify_max_abs_diff_fast_vs_066":
                (meta.get("verify") or {}).get("max_abs_diff_fast_vs_066"),
            "wall_seconds": meta.get("wall_seconds"),
            "event_count_matches_baseline": int(len(df)) == GATE_N_EVENTS,
        })

    if missing:
        print(f"[02] MISSING RUNS: {missing}", flush=True)
    per_run_df = pd.DataFrame(per_run_rows)
    per_group_df = pd.DataFrame(per_group_rows)
    per_variable_df = pd.DataFrame(per_variable_rows)
    comp_df = pd.DataFrame(comparability)
    comp_df.to_csv(OUT / "table_run_comparability.csv", index=False, encoding="utf-8-sig")

    # ---------------- sanity gate ----------------
    base = per_run_df[per_run_df["run"] == "baseline"]
    gate = {"n_events_expected": GATE_N_EVENTS,
            "n_events_actual": int(base["n_events"].iloc[0]) if not base.empty else None,
            "checks": [], "passed": True}
    if base.empty:
        gate["passed"] = False
        gate["checks"].append({"metric": "baseline_present", "ok": False})
    else:
        b = base.iloc[0]
        if int(b["n_events"]) != GATE_N_EVENTS:
            gate["passed"] = False
        for k, expected in GATE.items():
            actual = float(b[k])
            tol = 0.00005 if k.endswith("share") else 0.005
            ok = abs(round(actual, 4 if k.endswith("share") else 2) - expected) <= tol
            gate["checks"].append({"metric": k, "expected": expected,
                                   "actual_full": actual,
                                   "actual_rounded": round(actual, 4 if k.endswith("share") else 2),
                                   "ok": bool(ok)})
            gate["passed"] = gate["passed"] and ok
    (OUT / "02_sanity_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    print("[02] SANITY GATE:", json.dumps(gate, indent=2), flush=True)

    if len(per_run_df) < len(RUN_ORDER):
        print(f"[02] WARNING: only {len(per_run_df)}/{len(RUN_ORDER)} runs present; "
              f"dispersion tables below are on that reduced set.", flush=True)

    # ---------------- dispersion tables ----------------
    point_run = per_run_df[per_run_df["run"] == sur.MAIN_RUN_NAME].copy()
    point_group = per_group_df[per_group_df["run"] == sur.MAIN_RUN_NAME].copy()
    point_variable = per_variable_df[per_variable_df["run"] == sur.MAIN_RUN_NAME].copy()

    overall_map = {"upstream_share": "mean_u_share", "local_share": "mean_l_share",
                   "residual_share": "mean_r_share"}
    dominant_map = {"local_dominant_pct": "local_dominant_pct",
                    "residual_dominant_pct": "residual_dominant_pct",
                    "upstream_dominant_pct": "upstream_dominant_pct"}

    def simple_table(metric_map):
        rows = []
        for pg in sur.GROUP_ORDERS:
            subset = per_run_df if pg == "all" else per_run_df[per_run_df["perturbation_group"] == pg]
            if subset.empty:
                continue
            for mech, col in metric_map.items():
                vals = pd.to_numeric(subset[col], errors="coerce").dropna()
                rows.append({"mechanism": mech,
                             "point_estimate": float(point_run.iloc[0][col]),
                             "mean_across_runs": float(vals.mean()),
                             "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                             "min": float(vals.min()), "max": float(vals.max()),
                             "n_runs": int(len(vals)), "perturbation_group": pg})
        return pd.DataFrame(rows)

    overall_table = simple_table(overall_map)
    dominant_table = simple_table(dominant_map)

    by_metrics = ["mean_u_share", "mean_l_share", "mean_r_share",
                  "local_dominant_pct", "residual_dominant_pct", "upstream_dominant_pct"]
    group_table = sur.aggregate_uncertainty_table(
        source_df=per_group_df, group_col="station_group", metric_names=by_metrics,
        output_key="station_group", point_source_df=point_group)
    variable_table = sur.aggregate_uncertainty_table(
        source_df=per_variable_df, group_col="variable", metric_names=by_metrics,
        output_key="variable", point_source_df=point_variable)

    def round_mixed(df, key):
        out = df.copy()
        share = out["metric"].astype(str).str.endswith("_share")
        for col in ["point_estimate", "mean_across_runs", "sd", "min", "max"]:
            out[col] = np.where(share, out[col].round(4), out[col].round(2))
        out["n_runs"] = out["n_runs"].astype("Int64")
        return out[[key, "metric", "point_estimate", "mean_across_runs", "sd", "min",
                    "max", "n_runs", "perturbation_group"]]

    per_run_out = sur.format_numeric(
        per_run_df, pct_cols=["local_dominant_pct", "residual_dominant_pct",
                              "upstream_dominant_pct"])
    per_run_out.to_csv(OUT / "per_run_shares.csv", index=False, encoding="utf-8-sig")
    per_run_df.to_csv(OUT / "per_run_shares_full.csv", index=False, encoding="utf-8-sig")
    sur.format_numeric(overall_table).to_csv(
        OUT / "table_share_uncertainty_overall.csv", index=False, encoding="utf-8-sig")
    sur.format_numeric(dominant_table, pct_cols=["point_estimate", "mean_across_runs",
                                                 "sd", "min", "max"]).to_csv(
        OUT / "table_share_uncertainty_dominant.csv", index=False, encoding="utf-8-sig")
    # old schema (2-dp on everything, matching the superseded files) ...
    sur.format_numeric(group_table, pct_cols=["point_estimate", "mean_across_runs",
                                              "sd", "min", "max"]).to_csv(
        OUT / "table_share_uncertainty_by_group.csv", index=False, encoding="utf-8-sig")
    sur.format_numeric(variable_table, pct_cols=["point_estimate", "mean_across_runs",
                                                 "sd", "min", "max"]).to_csv(
        OUT / "table_share_uncertainty_by_variable.csv", index=False, encoding="utf-8-sig")
    # ... and the quotable version
    round_mixed(group_table, "station_group").to_csv(
        OUT / "table_share_uncertainty_by_group_full.csv", index=False, encoding="utf-8-sig")
    round_mixed(variable_table, "variable").to_csv(
        OUT / "table_share_uncertainty_by_variable_full.csv", index=False, encoding="utf-8-sig")
    per_group_df.to_csv(OUT / "per_run_by_waterbody.csv", index=False, encoding="utf-8-sig")
    per_variable_df.to_csv(OUT / "per_run_by_variable.csv", index=False, encoding="utf-8-sig")

    # ---------------- far-out run detection (reported, never winsorised) -----
    out_rows = []
    for col in ["mean_u_share", "mean_l_share", "mean_r_share", "local_dominant_pct",
                "residual_dominant_pct", "upstream_dominant_pct"]:
        vals = pd.to_numeric(per_run_df[col], errors="coerce")
        for i, run in enumerate(per_run_df["run"]):
            others = vals.drop(vals.index[i])
            mu, sd = others.mean(), others.std(ddof=1)
            z = (vals.iloc[i] - mu) / sd if sd and sd > 0 else np.nan
            out_rows.append({"run": run,
                             "perturbation_group": per_run_df["perturbation_group"].iloc[i],
                             "metric": col, "value": float(vals.iloc[i]),
                             "mean_of_other_runs": float(mu),
                             "sd_of_other_runs": float(sd),
                             "leave_one_out_z": float(z) if pd.notna(z) else np.nan})
    od = pd.DataFrame(out_rows)
    od.to_csv(OUT / "table_run_leave_one_out_z.csv", index=False, encoding="utf-8-sig")
    flagged = od[od["leave_one_out_z"].abs() >= 2.0].sort_values(
        "leave_one_out_z", key=lambda s: s.abs(), ascending=False)
    flagged.to_csv(OUT / "table_run_far_from_others.csv", index=False, encoding="utf-8-sig")
    print(f"[02] far-from-others rows (|leave-one-out z| >= 2): {len(flagged)}", flush=True)
    if not flagged.empty:
        print(flagged.to_string(index=False), flush=True)

    summary_md = sur.build_summary_markdown(
        successful_runs=per_run_df,
        overall_table=sur.format_numeric(overall_table),
        dominant_table=sur.format_numeric(dominant_table,
                                          pct_cols=["point_estimate", "mean_across_runs",
                                                    "sd", "min", "max"]),
        group_table=round_mixed(group_table, "station_group"),
        failures=[{"run": r, "error": "no per-run event file produced"} for r in missing],
    )
    (OUT / "share_uncertainty_summary.md").write_text(summary_md, encoding="utf-8")
    print("\n" + summary_md, flush=True)
    print("[02] wrote tables to", OUT, flush=True)


if __name__ == "__main__":
    main()
