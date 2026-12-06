"""Render and verify the three scoped observed series in the Source Data workbooks."""

from hashlib import sha256
from pathlib import Path

from matplotlib import dates, lines, patches, ticker
import pandas as pd


CURVES = {
    "Fig2d": ("Fig2", "d", "codmn_mg_l"),
    "Fig3d": ("Fig3", "d", "nh3_n_mg_l"),
    "Fig5b": ("Fig5", "b", "nh3_n_mg_l"),
}
CHAIN_COLORS = {677: "#176580", 664: "#249C54", 639: "#DA6655"}
LIAO_COLORS = {1800: "#959595", 1795: "#258F82", 1783: "#303438", 1778: "#247BA6"}


def read_panel(source: Path, name: str) -> pd.DataFrame:
    figure, letter, value = CURVES[name]
    # Excel numeric cells only guarantee 15 significant digits. Text preserves
    # the shortest decimal that reconstructs the original plotted binary64.
    frame = pd.read_excel(source / f"{figure}.xlsx", sheet_name=letter, dtype={value: str})
    frame[value] = frame[value].map(float, na_action="ignore")
    frame["timestamp_local"] = pd.to_datetime(frame.timestamp_local)
    return frame


def point_digest(points, column):
    """Hash the ordered plotting timestamps and exact binary64 values."""
    digest = sha256()
    for timestamp, value in zip(points.timestamp_local, points[column]):
        digest.update(f"{timestamp.isoformat()},{float(value).hex()}\n".encode("ascii"))
    return digest.hexdigest()


def verify_curves(source):
    index = pd.read_csv(source.parent / "CURVE_SOURCE_INDEX.csv")
    expected = {
        "Fig2d": {931: 4413},
        "Fig3d": {684: 55, 689: 55, 677: 39, 664: 55, 639: 55},
        "Fig5b": {1800: 90, 1795: 90, 1783: 46, 1778: 90},
    }
    assert set(index.panel) == set(expected)
    verified = {}
    for name, counts in expected.items():
        frame = read_panel(source, name)
        column = CURVES[name][2]
        observations = frame[frame.row_type.eq("observation")]
        markers = frame[frame.row_type.eq("onset")]
        info = index[index.panel.eq(name)].set_index("station_id")
        groups = observations.groupby("station_id", sort=False)
        assert groups.size().to_dict() == counts == info.n_points.to_dict(), name
        for station, points in groups:
            timestamps = points.timestamp_local
            record = info.loc[station]
            assert timestamps.is_unique and timestamps.is_monotonic_increasing, (name, station)
            assert timestamps.diff().dropna().dt.total_seconds().mod(14_400).eq(0).all()
            assert [timestamps.iloc[0], timestamps.iloc[-1]] == [
                pd.Timestamp(record.first_point_local), pd.Timestamp(record.last_point_local)]
            assert timestamps.between(pd.Timestamp(record.window_start_local),
                                       pd.Timestamp(record.window_end_local)).all()
            if record.end_inclusive == "no":
                assert timestamps.lt(pd.Timestamp(record.window_end_local)).all()
            assert points[column].isna().sum() == record.n_missing_concentration
            assert point_digest(points, column) == record.ordered_points_sha256, (name, station)
        lookup = observations.set_index(["station_id", "timestamp_local"])[column]
        assert len(markers) == {"Fig2d": 18, "Fig3d": 3, "Fig5b": 3}[name]
        assert all(lookup.loc[(row.station_id, row.timestamp_local)] == getattr(row, column)
                   for row in markers.itertuples())
        verified[name] = {
            "points_by_station": counts,
            "onset_markers": len(markers),
            "intervals": frame.row_type.value_counts().drop(["observation", "onset"]).to_dict(),
        }
    return verified


def draw_fig2d(ax, frame):
    points = frame[frame.row_type.eq("observation")]
    markers = frame[frame.row_type.eq("onset")]
    intervals = frame[frame.row_type.eq("display_interval")]
    unknown = pd.Series(False, index=points.index)
    for row in intervals.itertuples():
        start, end = pd.Timestamp(row.interval_start_local), pd.Timestamp(row.interval_end_local)
        status = row.interval_kind == "status_unavailable"
        ax.axvspan(start, end, color="#AEB4BB", alpha=.14 if status else .22, lw=0)
        if status:
            unknown |= points.timestamp_local.between(start, end)
    ax.plot(points.timestamp_local, points.codmn_mg_l.where(~unknown), color="#767676", lw=.35)
    ax.plot(points.timestamp_local, points.codmn_mg_l.where(unknown), color="#767676", lw=.2, alpha=.28)
    boundary = markers.class_iv_boundary_mg_l.iloc[0]
    ax.axhline(boundary, color="#272727", lw=.7, ls=(0, (3, 2)))
    onset, = ax.plot(markers.timestamp_local, markers.codmn_mg_l, marker="o", ms=3.4,
                     mfc="#C94B4B", mec="white", mew=.5, ls="none", label="Onset")
    ax.set(xlim=(points.timestamp_local.iloc[0], points.timestamp_local.iloc[-1]), ylim=(0, 25),
           yticks=[0, 6, 12, 18, 24], ylabel=r"COD$_{\mathrm{Mn}}$ (mg/L)")
    ax.xaxis.set_major_locator(dates.MonthLocator(bymonth=[3, 9]))
    ax.xaxis.set_major_formatter(dates.DateFormatter("%Y-%m"))
    ax.annotate("Class IV", (.025, boundary), xycoords=ax.get_yaxis_transform(),
                xytext=(0, 2), textcoords="offset points", fontsize=7)
    handles = [onset]
    for kind, alpha, label in [("missing_concentration", .22, "Missing"),
                               ("status_unavailable", .14, "Status unavailable")]:
        if intervals.interval_kind.eq(kind).any():
            handles.append(patches.Patch(facecolor="#AEB4BB", alpha=alpha, label=label))
    ax.legend(handles=handles, loc="upper left", ncol=len(handles), frameon=False, fontsize=7)
    ax.tick_params(labelsize=7)


def draw_fig3d(ax, frame):
    observations = frame[frame.row_type.eq("observation")]
    handles = []
    for station, points in observations.groupby("station_id", sort=False):
        if points.curve_role.iloc[0] == "candidate":
            ax.plot(points.timestamp_local, points.nh3_n_mg_l, lw=.7, color="#E7B65F",
                    alpha=.66, ls=(0, (2, 1.4)), zorder=2)
        else:
            line, = ax.plot(points.timestamp_local, points.nh3_n_mg_l, lw=1.25,
                            color=CHAIN_COLORS[station], label=str(int(station)), zorder=3)
            handles.append(line)
    for row in frame[frame.row_type.eq("onset")].itertuples():
        t = row.timestamp_local
        color = CHAIN_COLORS[row.station_id]
        ax.axvline(t, color=color, lw=.65, ls=(0, (2, 1.6)), alpha=.7, zorder=1)
        ax.text(t, .70, str(int(row.station_id)), transform=ax.get_xaxis_transform(),
                color=color, ha="center", va="bottom", fontsize=7)
        ax.plot(t, row.nh3_n_mg_l, marker="v", ms=4.8, mfc=color, mec="white", mew=.55, zorder=6)
    ax.set(xlim=pd.to_datetime(["2021-02-03", "2021-02-12"]), yscale="log", ylim=(.5, 16),
           ylabel=r"NH$_3$–N (mg/L)")
    ax.set_yticks([1, 10], ["1", "10"])
    ax.set_xticks(pd.to_datetime(["2021-02-04", "2021-02-08", "2021-02-12"]),
                  ["Feb 4", "Feb 8", "Feb 12"])
    handles.extend([lines.Line2D([], [], color="#E7B65F", lw=.8, ls="--", label="Other candidates"),
                    lines.Line2D([], [], color=".3", marker="v", ls="none", label="Onset")])
    ax.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=7)


def draw_fig5b(ax, frame):
    contract = frame[frame.row_type.eq("release_window")].iloc[0]
    start = pd.Timestamp(contract.release_start_local)
    end = pd.Timestamp(contract.release_end_local)
    boundary = contract.class_iv_boundary_mg_l
    annot = "#656B72"
    ax.axvspan(start, end, color=annot, alpha=.08, zorder=0, lw=0)
    for t in (start, end):
        ax.axvline(t, color=annot, lw=.6, ls=(0, (2, 2)), zorder=1, alpha=.75)
    ax.axhline(boundary, color=annot, lw=.7, ls=(0, (2, 2)), zorder=1, alpha=.9)
    observations = frame[frame.row_type.eq("observation")]
    for station, points in observations.groupby("station_id", sort=False):
        ax.plot(points.timestamp_local, points.nh3_n_mg_l, lw=1.1, color=LIAO_COLORS[station],
                ls=(0, (3.5, 2)) if station == 1800 else "-", label=points.station_name.iloc[0],
                zorder=3, solid_capstyle="round")
        markers = frame[frame.row_type.eq("onset") & frame.station_id.eq(station)]
        for row in markers.itertuples():
            ax.plot([row.timestamp_local], [row.nh3_n_mg_l], marker="v", ms=4.2,
                    mfc="white", mec=LIAO_COLORS[station], mew=.85, ls="none", zorder=5)
    ax.text(start + (end - start) / 2, .78, "Reported release", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=7, color=annot)
    ax.annotate("Class IV", (.99, boundary), xycoords=ax.get_yaxis_transform(),
                xytext=(0, 2), textcoords="offset points", ha="right", fontsize=7, color=annot)
    ax.set(yscale="log", ylim=(.018, 72), ylabel=r"NH$_3$–N (mg/L)", xlabel="April 2021",
           xlim=(pd.Timestamp(contract.chart_start_local),
                 pd.Timestamp(contract.chart_end_exclusive_local) - pd.Timedelta(hours=4)))
    ax.set_yticks([.1, 1, 10], ["0.1", "1", "10"])
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.set_xticks(pd.to_datetime(["2021-04-14", "2021-04-18", "2021-04-22", "2021-04-26"]),
                  ["04.14", "04.18", "04.22", "04.26"])
    ax.grid(axis="y", color=".88", linewidth=.45)
    handles, _ = ax.get_legend_handles_labels()
    handles.append(lines.Line2D([], [], color=".2", marker="v", mfc="white", ls="none", label="Onset"))
    ax.legend(handles=handles, loc="upper left", ncol=2, frameon=False, fontsize=7)


DRAW = {"Fig2d": draw_fig2d, "Fig3d": draw_fig3d, "Fig5b": draw_fig5b}
