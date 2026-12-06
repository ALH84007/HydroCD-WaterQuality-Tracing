"""Attribution value of each monitoring section (Supplementary Text 18).

The thinning analysis asks what happens to attributability when the network is
reduced at random. This asks the complementary, actionable question: which
individual sections carry the attribution capacity of the present network.

For each section s we compute
  n_served        sections for which s is an admissible upstream section
  n_sole_witness  sections for which s is the ONLY admissible upstream section
  events_orphaned events at other sections that lose all admissible upstream
                  geometry if s is removed
  events_at_self  events observed at s itself, which are lost if s is removed

A section with a high `events_orphaned` is load-bearing: decommissioning it
removes the attribution capacity of downstream sections, not only its own
observations. This is a criterion orthogonal to the coverage and
representativeness criteria that govern conventional network design.

Pure topology, as in run_station_thinning.py. Removed sections still relay
flow, so only the counted set changes.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = ROOT / "draft" / "SI" / "data" / "expAB"

STATIONS_PATH = ROOT / "data" / "real" / "stations_info.csv"
EVENTS_PATH = ROOT / "draft" / "SI" / "data" / "table_w_positive_event_details.csv"

VALUE_OUT = OUT_DIR / "table_station_attribution_value.csv"
SUMMARY_OUT = OUT_DIR / "station_attribution_value_summary.md"

# reuse the reachability machinery so the two analyses cannot drift apart
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "thinning_module", OUT_DIR / "run_station_thinning.py"
)
_thin = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_thin)


def main() -> None:
    stations = pd.read_csv(STATIONS_PATH, dtype={"station_id": str})
    station_ids = stations["station_id"].astype(str).to_numpy()
    station_set = set(station_ids.tolist())

    events = pd.read_csv(EVENTS_PATH, dtype=str)
    events.columns = [c.lstrip("\ufeff") for c in events.columns]
    ev_counts = events["target_station_id"].value_counts().to_dict()

    reverse_adj = _thin.build_reverse_adjacency()
    print("[value] computing reachable upstream sets...")
    reach = {s: _thin.reachable_upstream(s, reverse_adj) & station_set for s in station_ids}

    # admissible upstream monitoring sections of each section
    served = defaultdict(list)     # s -> sections it serves as admissible upstream
    sole = defaultdict(list)       # s -> sections for which it is the only one
    for dst, ups in reach.items():
        for u in ups:
            served[u].append(dst)
        if len(ups) == 1:
            sole[next(iter(ups))].append(dst)

    rows = []
    for s in station_ids:
        orphaned = sum(ev_counts.get(d, 0) for d in sole.get(s, []))
        rows.append(
            {
                "station_id": s,
                "n_served": len(served.get(s, [])),
                "n_sole_witness": len(sole.get(s, [])),
                "events_orphaned": int(orphaned),
                "events_at_self": int(ev_counts.get(s, 0)),
                "n_own_upstream": len(reach[s]),
            }
        )
    out = pd.DataFrame(rows).merge(
        stations[["station_id", "basin", "river", "section_name", "longitude", "latitude"]],
        on="station_id", how="left", validate="one_to_one",
    ).sort_values("events_orphaned", ascending=False)
    out.to_csv(VALUE_OUT, index=False, encoding="utf-8-sig")
    print(f"[value] wrote {VALUE_OUT.name}")

    total_events = int(sum(ev_counts.values()))
    attributable = sum(v for k, v in ev_counts.items() if len(reach.get(k, ())) > 0)
    n_sole_dep = sum(1 for d, ups in reach.items() if len(ups) == 1)

    # concentration: how much of the attribution capacity sits on how few sections
    ranked = out["events_orphaned"].to_numpy()
    cum = np.cumsum(ranked)
    tot_orphanable = int(cum[-1]) if len(cum) else 0
    def n_for(frac: float) -> int:
        if tot_orphanable == 0:
            return 0
        return int(np.searchsorted(cum, frac * tot_orphanable) + 1)

    lines = [
        "# Attribution value of individual sections",
        "",
        "Which sections carry the attribution capacity of the present network.",
        "Pure topology; removed sections still relay flow.",
        "",
        "## Overall",
        "",
        f"- sections: {len(station_ids)}",
        f"- events: {total_events}",
        f"- events with admissible upstream geometry: {attributable} ({attributable/total_events:.2%})",
        f"- sections whose attributability rests on a **single** upstream section: "
        f"{n_sole_dep} ({n_sole_dep/len(station_ids):.2%} of all sections)",
        f"- events that would be orphaned by removing their sole upstream witness: "
        f"{tot_orphanable} ({tot_orphanable/total_events:.2%} of all events)",
        "",
        "## Concentration of attribution capacity",
        "",
        "| share of orphanable events | sections required |",
        "|---|---|",
    ]
    for f in (0.5, 0.8, 0.9):
        lines.append(f"| {f:.0%} | {n_for(f)} |")

    lines += [
        "",
        "## Twenty most load-bearing sections",
        "",
        "| rank | station | river | basin | served | sole witness for | events orphaned |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(out.head(20).itertuples(index=False), start=1):
        lines.append(
            f"| {i} | {r.station_id} | {r.river} | {r.basin} | {r.n_served} | "
            f"{r.n_sole_witness} | {r.events_orphaned} |"
        )

    lines += [
        "",
        "## Reading",
        "",
        "Conventional network design ranks sections by coverage, representativeness",
        "or contamination-detection likelihood. None of those criteria identifies a",
        "section whose value lies in making a *different* section attributable. The",
        "ranking above is that criterion, and it is computable from topology alone,",
        "so it transfers to any network with a mapped channel graph.",
    ]
    SUMMARY_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[value] wrote {SUMMARY_OUT.name}")


if __name__ == "__main__":
    main()
