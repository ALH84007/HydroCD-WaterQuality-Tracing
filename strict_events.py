"""Run the strict national event detector with authorized local measurements.

Use Beijing local timestamps without a time-zone offset in the `tm` column.
The output includes station identifiers and event times. Keep it in an
authorised directory. The public verifier uses the released inventories.
"""

import argparse
from collections import defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd


def segments(rows, rule, pve):
    """Frozen Boolean gap handling, after the arm-specific missing-row filter."""
    bad = rows[rule].to_numpy() >= pve.THRESHOLD
    prefix = np.r_[0, np.cumsum(bad)]
    blocks = np.asarray(pve.bridge_and_segment(bad, pve.G_CLEAN), dtype=int).reshape(-1, 2)
    if not len(blocks):
        return np.empty((0, 4), dtype=int)
    start, stop = blocks.T
    assert bad[start].all() and bad[stop - 1].all()
    nbad, span = prefix[stop] - prefix[start], stop - start
    return np.column_stack([start, stop - 1, nbad, span])


def combine(station, frame, pve):
    comp = frame[frame.water_quality_class.notna()]
    seg = segments(comp, "water_quality_class", pve)
    ctime = comp.tm.to_numpy()
    cvars = [f"cls_{v}" for v in pve.VARS]
    selected = comp.iloc[seg[:, 0]]
    hits = (selected[cvars].to_numpy() >= pve.THRESHOLD)
    fallback = ~hits.any(axis=1)
    names = np.asarray(pve.VARS)
    if fallback.any():
        vars_fallback, _ = pve.dominant_rule_variable_4(selected.iloc[fallback])
        hits[fallback] = vars_fallback[:, None] == names[None, :]
    found = []
    for i, j in zip(*np.nonzero(hits)):
        start, end, bad, span = seg[i]
        found.append((station, names[j], ctime[start], ctime[end], bad, span, span-bad, bool(fallback[i])))

    # Taxonomy is assigned from the composite process occupying the onset row.
    # This uses both eligible and isolated composite regimes, as in the archive.
    region = np.full(len(comp), -1, dtype=int)
    for i, (start, end, _, _) in enumerate(seg):
        region[start:end + 1] = i
    point_lookup = pd.Index(ctime)
    out = {"composite": found}
    for arm, source in [("PV", frame), ("PVS1", comp)]:
        out[arm] = []
        for var in pve.VARS:
            col = f"cls_{var}"
            use = source[source[col].notna()]
            a = use.tm.to_numpy()
            blocks = segments(use, col, pve)
            offsets = point_lookup.get_indexer(a[blocks[:, 0]])
            for (start, end, bad, span), loc in zip(blocks, offsets):
                onset = a[start]
                if loc < 0:
                    tax = "N-BLANKROW"
                elif region[loc] < 0:
                    tax = "N-NOCROSS"
                elif ctime[seg[region[loc], 0]] < onset:
                    tax = "N-SWALLOWED"
                else:
                    tax = "N-SAMESTEP-OTHERLABEL"
                out[arm].append((station, var, onset, a[end], bad, span, span-bad, False, tax))
    return out


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", required=True, type=Path,
                        help="Observation CSV with Beijing local times in tm, without an offset.")
    parser.add_argument("--stations", required=True, type=Path,
                        help="Station CSV with station_id and type_id columns.")
    parser.add_argument("--output", required=True, type=Path,
                        help="Authorised directory for station-keyed results.")
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    path = base / "code/draft/SI/data/expAB/per_variable_events/01_build_per_variable_events.py"
    spec = spec_from_file_location("archived_rules", path)
    pve = module_from_spec(spec)
    spec.loader.exec_module(pve)
    pve._selftest()
    cols = ["station_id", "tm", "water_quality_class", *pve.VARS]
    frame = pd.read_csv(args.observations, usecols=cols)
    frame["tm"] = pd.to_datetime(frame.tm, errors="coerce")
    frame = frame[frame.tm.le(pd.Timestamp("2025-03-01 08:00"))].dropna(subset=["station_id"]).copy()
    if frame.duplicated(["station_id", "tm"]).any():
        raise ValueError("Duplicate station and timestamp in the authorized observations.")
    stations = pd.read_csv(args.stations, encoding="utf-8-sig", usecols=["station_id","type_id"])
    frame["type_id"] = frame.station_id.map(stations.set_index("station_id").type_id)
    frame["water_quality_class"] = pd.to_numeric(frame.water_quality_class, errors="coerce")
    frame.sort_values(["station_id","tm"],kind="stable",inplace=True)
    pve.add_variable_classes(frame)
    events = defaultdict(list)
    for station, data in frame.groupby("station_id", sort=False):
        for arm, rows in combine(station, data, pve).items():
            events[arm].extend(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    columns = ["station_id","variable","onset","end","bad_steps","span_steps","bridges","fallback"]
    for arm, rows in events.items():
        header = columns if arm=="composite" else [*columns,"composite_taxonomy"]
        table = pd.DataFrame(rows,columns=header)
        table[table.bad_steps.ge(pve.L_BAD_MIN)].to_parquet(args.output/f"{arm}_strict.parquet",index=False)
        print(f"{arm}: {table.bad_steps.ge(pve.L_BAD_MIN).sum():,} retained onset rows")


if __name__ == "__main__":
    run()
