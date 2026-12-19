"""Build all CCT paper figures and tables."""

from __future__ import annotations

import argparse
import math
import re
import shutil
from typing import Iterable, Sequence
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "CCT_docs" / "results_v2"
DEFAULT_DOCS = ROOT / "CCT_docs"
SCENARIOS = ["I", "R1", "R2", "S1", "S2", "S3", "S4", "S5"]
OUTCOMES = ["continuous", "binary"]


@dataclass(frozen=True)
class MethodStyle:
    label: str
    color: str
    linestyle: str
    marker: str
    hatch: str
    linewidth: float = 1.55
    zorder: int = 4


STYLES = MappingProxyType(
    {
        "no_borrowing": MethodStyle("No borrowing", "#595959", ":", "o", ".."),
        "pooling": MethodStyle("Pooling", "#CC79A7", "-.", "v", "//"),
        "standard_uip": MethodStyle("Full-borrow UIP", "#0072B2", "--", "s", r"\\"),
        "ps_power_prior": MethodStyle("Fixed-budget PS-PP", "#E69F00", "-.", "^", "xx"),
        "no_ps": MethodStyle("No-PS UIP", "#8C564B", ":", "P", "oo"),
        "ps_sam": MethodStyle("Matched adaptive mixture", "#D55E00", ":", "X", "--"),
        "ps_uip_c": MethodStyle("PS-UIP", "#56B4E9", "--", "h", "++"),
        "ps_uip_psonly": MethodStyle(
            r"rPS-UIP ($\rho_k$ only)", "#56B4E9", "--", "P", "++"
        ),
        "rps_uip": MethodStyle("rPS-UIP", "#009E73", "-", "D", "", 2.2, 10),
    }
)

OC_METHODS = ["no_borrowing", "standard_uip", "ps_power_prior", "ps_sam", "rps_uip"]
SWEEP_METHODS = ["standard_uip", "ps_power_prior", "ps_sam", "rps_uip"]
PARETO_METHODS = [
    "no_borrowing", "standard_uip", "ps_power_prior", "no_ps",
    "ps_sam", "ps_uip_c", "rps_uip",
]
APP_METHODS = ["standard_uip", "ps_power_prior", "ps_sam", "ps_uip_c", "rps_uip"]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.2,
        "axes.titlesize": 8.4,
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.8,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.linestyle": ":",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.33,
        "hatch.linewidth": 0.6,
        "savefig.facecolor": "white",
    }
)


def _require_columns(data: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = sorted(columns.difference(data.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {', '.join(missing)}")


def _read_csv(results: Path, stem: str) -> pd.DataFrame:
    path = results / f"psuipc_{stem}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def wilson_interval(rate, n) -> tuple[np.ndarray, np.ndarray]:
    """Return Wilson 95% bounds clipped to the unit interval."""
    rate = np.asarray(rate, dtype=float)
    n = np.asarray(n, dtype=float)
    if np.any(n <= 0):
        raise ValueError("Wilson intervals require positive sample sizes")
    z = 1.959963984540054
    denominator = 1.0 + z * z / n
    center = (rate + z * z / (2.0 * n)) / denominator
    half = z * np.sqrt(rate * (1.0 - rate) / n + z * z / (4.0 * n * n)) / denominator
    return np.clip(center - half, 0.0, 1.0), np.clip(center + half, 0.0, 1.0)


def _style_handle(key: str, line: bool = True) -> Line2D:
    style = STYLES[key]
    return Line2D(
        [], [], color=style.color, marker=style.marker, markeredgecolor="white",
        markeredgewidth=0.45, markersize=4.6,
        linestyle=style.linestyle if line else "none", linewidth=style.linewidth,
        label=style.label,
    )


def _shared_legend(fig, methods: list[str], line: bool = True):
    return fig.legend(
        handles=[_style_handle(method, line) for method in methods],
        loc="lower center", bbox_to_anchor=(0.5, 0.012), ncol=len(methods),
        columnspacing=0.95, handletextpad=0.4,
        handlelength=2.35 if line else 0.8, borderaxespad=0,
    )


def _panel_label(ax, label: str) -> None:
    ax.text(
        0.01, 1.15, label, transform=ax.transAxes, ha="left", va="bottom",
        fontweight="bold", clip_on=False,
    )


def _bbox(artist, renderer):
    try:
        box = artist.get_window_extent(renderer)
    except (AttributeError, TypeError, ValueError):
        return None
    if box is None or not np.isfinite(box.extents).all() or box.width <= 0 or box.height <= 0:
        return None
    return box


def _legend_child(artist, legends) -> bool:
    return any(artist is legend or artist in legend.findobj() for legend in legends)


def assert_no_overlaps(fig, name: str) -> None:
    """Enforce text separation and external shared legends."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legends = list(fig.legends)
    failures = []
    texts = []
    # Locator objects retain ticks beyond the limits. Only check drawn ticks.
    hidden = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - 1e-10 <= tick.get_loc() <= hi + 1e-10:
                    hidden.update((tick.label1, tick.label2))
    for text in fig.findobj(Text):
        if text in hidden:
            continue
        if not text.get_visible() or not text.get_text().strip() or _legend_child(text, legends):
            continue
        box = _bbox(text, renderer)
        if box is not None:
            texts.append((text, box))
    for index, (left, left_box) in enumerate(texts):
        for right, right_box in texts[index + 1 :]:
            if left_box.overlaps(right_box):
                failures.append(f"text {left.get_text()!r} overlaps {right.get_text()!r}")
    for index, legend in enumerate(legends):
        legend_box = _bbox(legend, renderer)
        if legend_box is not None:
            for other in legends[index + 1:]:
                if legend_box.overlaps(other.get_window_extent(renderer)):
                    failures.append("legend groups overlap")
            for ax in fig.axes:
                if legend_box.overlaps(ax.get_window_extent(renderer)):
                    failures.append("shared legend overlaps a plot axes")
            for text, box in texts:
                if box.overlaps(legend_box):
                    failures.append(f"legend intersects {text.get_text()}")
    # Draw just the data artists into a transparent, independent canvas.
    # This includes collections (bands, scatter and error bars) and strokes.
    from matplotlib.backends.backend_agg import RendererAgg
    mask = RendererAgg(int(fig.bbox.width), int(fig.bbox.height), fig.dpi)
    for ax in fig.axes:
        for artist in [*ax.lines, *ax.collections, *ax.patches]:
            if artist.get_visible():
                artist.draw(mask)
    ink = np.asarray(mask.buffer_rgba())[::-1,:,3]
    for text, box in texts:
        x0,y0,x1,y1 = box.extents
        if x0 < 0 or y0 < 0 or x1 > fig.bbox.width or y1 > fig.bbox.height:
            failures.append(f"outside canvas {text.get_text()}")
        if ink[max(0,int(y0)):int(np.ceil(y1)),max(0,int(x0)):int(np.ceil(x1))].any():
            failures.append(f"data intersects {text.get_text()}")
    annotations = []
    for text, box in texts:
        ax = text.axes
        if ax is None or text in [ax.title, ax.xaxis.label, ax.yaxis.label]:
            continue
        if text in ax.get_xticklabels() or text in ax.get_yticklabels():
            continue
        annotations.append((text, box))
    for text, text_box in annotations:
        ax = text.axes
        for patch in ax.patches:
            if patch is ax.patch or isinstance(patch, FancyArrowPatch) or not patch.get_visible():
                continue
            patch_box = _bbox(patch, renderer)
            if patch_box is not None and text_box.overlaps(patch_box):
                failures.append(f"annotation {text.get_text()!r} overlaps a data patch")
        for line in ax.lines:
            if not line.get_visible() or line.get_marker() in (None, "None", ""):
                continue
            xy = np.column_stack([line.get_xdata(orig=False), line.get_ydata(orig=False)])
            if not len(xy):
                continue
            display = ax.transData.transform(xy)
            radius = max(line.get_markersize() * fig.dpi / 144.0, 1.0)
            hit = (
                (display[:, 0] >= text_box.x0 - radius)
                & (display[:, 0] <= text_box.x1 + radius)
                & (display[:, 1] >= text_box.y0 - radius)
                & (display[:, 1] <= text_box.y1 + radius)
            )
            if np.any(hit):
                failures.append(f"annotation {text.get_text()!r} overlaps a data marker")
    if failures:
        raise RuntimeError(
            f"{name} failed zero-overlap checks:\n  - " + "\n  - ".join(failures[:25])
        )


def _save_figure(fig, basename: str, docs: Path, previews: Path | None = None) -> None:
    figures = docs / "figures"
    previews = previews or docs / "_preview_bw"
    figures.mkdir(parents=True, exist_ok=True)
    previews.mkdir(parents=True, exist_ok=True)
    fig.set_dpi(300)
    assert_no_overlaps(fig, basename)
    pdf = figures / f"{basename}.pdf"
    png = figures / f"{basename}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    with Image.open(png) as image:
        image.convert("L").save(previews / png.name, dpi=(300, 300))
    plt.close(fig)


def _summary_rows(data, outcome, alternative, method):
    rows = data[
        (data.outcome == outcome)
        & ((data.theta_true > 0) == alternative)
        & (data.method == method)
    ].set_index("scenario")
    missing = [scenario for scenario in SCENARIOS if scenario not in rows.index]
    if missing:
        raise ValueError(f"{method}/{outcome} is missing scenarios {missing}")
    return rows.loc[SCENARIOS]


def figure_oc_tradeoff(primary: pd.DataFrame, docs: Path, previews: Path | None = None) -> None:
    _require_columns(primary, {"outcome", "scenario", "theta_true", "method", "R", "decision"}, "primary summary")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.1))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.93, bottom=0.185, hspace=0.42, wspace=0.22)
    letters = iter("abcd")
    for row, outcome in enumerate(OUTCOMES):
        for col, alternative in enumerate((False, True)):
            ax = axes[row, col]
            for band in range(0, len(SCENARIOS), 2):
                ax.axvspan(band - 0.5, band + 0.5, color="#F1F3F4", zorder=0)
            for index, method in enumerate(OC_METHODS):
                style = STYLES[method]
                rows = _summary_rows(primary, outcome, alternative, method)
                rates = rows.decision.to_numpy(float)
                lower, upper = wilson_interval(rates, rows.R.to_numpy(float))
                x = np.arange(len(SCENARIOS)) + (index - 2) * 0.115
                ax.errorbar(
                    x, rates,
                    yerr=np.maximum(0.0, np.vstack([rates - lower, upper - rates])),
                    fmt=style.marker, color=style.color, markersize=3.8,
                    markeredgecolor="white", markeredgewidth=0.4,
                    elinewidth=0.85, capsize=1.2, linewidth=0, zorder=style.zorder,
                )
            ax.set_xlim(-0.55, len(SCENARIOS) - 0.45)
            ax.set_xticks(range(len(SCENARIOS)), SCENARIOS)
            ax.set_ylabel("Rejection rate")
            if alternative:
                ax.set_title(f"{outcome.title()} · Alternative rejection rate")
                ax.set_ylim(-0.04, 1.05)
            else:
                ax.set_title(f"{outcome.title()} · Type I error\nTarget: 0.05")
                ax.axhline(0.05, color="#303030", linestyle="--", linewidth=0.85)
                visible = primary[
                    (primary.outcome == outcome) & (primary.theta_true == 0)
                    & primary.method.isin(OC_METHODS)
                ]
                _, upper = wilson_interval(visible.decision, visible.R)
                ax.set_ylim(-0.04, max(0.12, min(1.05, float(upper.max()) * 1.18)))
            _panel_label(ax, f"({next(letters)})")
    _shared_legend(fig, OC_METHODS, line=False)
    _save_figure(fig, "fig_oc_tradeoff", docs, previews)


def figure_sweep(sweep: pd.DataFrame, docs: Path, previews: Path | None = None) -> None:
    _require_columns(sweep, {"outcome", "theta_true", "method", "delta", "R", "decision", "rmse"}, "sweep summary")
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.7))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.92, bottom=0.19, hspace=0.48, wspace=0.31)
    panel = 0
    for row, outcome in enumerate(OUTCOMES):
        for col in range(3):
            ax = axes[row, col]
            alternative = col == 2
            subset = sweep[(sweep.outcome == outcome) & ((sweep.theta_true > 0) == alternative)]
            for method in SWEEP_METHODS:
                style = STYLES[method]
                rows = subset[subset.method == method].sort_values("delta")
                if rows.empty:
                    raise ValueError(f"sweep is missing {outcome}/{method}")
                x = rows.delta.to_numpy(float)
                y = rows["rmse" if col == 1 else "decision"].to_numpy(float)
                if col != 1:
                    lower, upper = wilson_interval(y, rows.R.to_numpy(float))
                    ax.fill_between(x, lower, upper, color=style.color, alpha=0.10, linewidth=0)
                ax.plot(
                    x, y, color=style.color, linestyle=style.linestyle,
                    marker=style.marker, markersize=3.8, markeredgecolor="white",
                    markeredgewidth=0.4, linewidth=style.linewidth, zorder=style.zorder,
                )
            titles = [
                "Type I error\nTarget: 0.05",
                r"$\mathrm{RMSE}_0$ $\downarrow$ Lower is better",
                "Alternative rejection rate",
            ]
            ax.set_title(titles[col])
            ax.set_xticks([-0.8, -0.4, 0, 0.4, 0.8])
            if row == 1:
                ax.set_xlabel(r"Control drift $\delta$")
            if col == 0:
                ax.set_ylabel(outcome.title())
                ax.axhline(0.05, color="#303030", linestyle="--", linewidth=0.85)
            if col in (0, 2):
                ax.set_ylim(0, 1.02)
            _panel_label(ax, f"({chr(ord('a') + panel)})")
            panel += 1
    _shared_legend(fig, SWEEP_METHODS)
    _save_figure(fig, "fig_sweep", docs, previews)


def _place_direct_labels(ax, points) -> None:
    candidates = [
        (7, 7, "left", "bottom"), (7, -7, "left", "top"),
        (-7, 7, "right", "bottom"), (-7, -7, "right", "top"),
        (11, 0, "left", "center"), (-11, 0, "right", "center"),
        (0, 11, "center", "bottom"), (0, -11, "center", "top"),
    ]
    occupied = []
    pixels = ax.transData.transform(np.array([[x, y] for x, y, _, _ in points]))
    renderer = ax.figure.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    for x, y, label, color in points:
        accepted = None
        preferred = {
            "No-PS UIP": [(8, -3, "left", "top")],
            "PS-UIP": [(-7, -3, "right", "top")],
            "rPS-UIP": [(7, 5, "left", "bottom")],
            "Full-borrow UIP": [(-5, -12, "right", "top")],
        }
        for dx, dy, ha, va in preferred.get(label, []) + candidates:
            artist = ax.annotate(
                label, (x, y), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va=va, fontsize=5.8, color=color, annotation_clip=False,
            )
            ax.figure.canvas.draw()
            box = artist.get_window_extent(renderer).expanded(1.04, 1.12)
            inside_axes = (
                box.x0 >= axes_box.x0 and box.x1 <= axes_box.x1
                and box.y0 >= axes_box.y0 and box.y1 <= axes_box.y1
            )
            crosses = any(line.get_transform().transform_path(line.get_path()).intersects_bbox(
                box.padded(ax.figure.dpi / 72), filled=False) for line in ax.lines)
            if inside_axes and not crosses and not any(box.overlaps(other) for other in occupied) and not any(box.padded(4.2 * ax.figure.dpi / 72).contains(px, py) for px, py in pixels):
                accepted = box
                break
            artist.remove()
        if accepted is None:
            raise RuntimeError(f"Could not place non-overlapping label {label!r}")
        occupied.append(accepted)


def _pareto_points(primary, outcome):
    null = primary[(primary.outcome == outcome) & (primary.theta_true == 0)]
    points = []
    for method in PARETO_METHODS:
        rows = null[null.method == method].set_index("scenario")
        needed = ["I", "S1", "S2", "S3", "S4"]
        missing = [scenario for scenario in needed if scenario not in rows.index]
        if missing:
            raise ValueError(f"primary summary is missing {outcome}/{method}/{missing}")
        worst = float(rows.loc[["S1", "S2", "S3", "S4"], "rmse"].max())
        agreement = float(rows.loc["I", "rmse"])
        points.append((worst, agreement, STYLES[method].label, STYLES[method].color))
    return points


def _borrow_value(primary, outcome, method, scenario):
    rows = primary[
        (primary.outcome == outcome) & (primary.theta_true == 0)
        & (primary.method == method) & (primary.scenario == scenario)
    ]
    if len(rows) != 1:
        raise ValueError(f"Expected one {outcome}/{method}/{scenario} null row")
    return float(rows.iloc[0].mean_M)


def figure_pareto_borrow(primary: pd.DataFrame, docs: Path, previews: Path | None = None) -> None:
    _require_columns(primary, {"outcome", "scenario", "theta_true", "method", "rmse", "mean_M"}, "primary summary")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), dpi=300)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.925, bottom=0.17, hspace=0.52, wspace=0.28)
    for col, outcome in enumerate(OUTCOMES):
        ax = axes[0, col]
        points = _pareto_points(primary, outcome)
        for method, (x, y, _, _) in zip(PARETO_METHODS, points):
            style = STYLES[method]
            ax.scatter(
                x, y, s=22 if method == "rps_uip" else 27,
                marker=style.marker, color=style.color, edgecolor="white",
                linewidth=0.5, zorder=style.zorder,
            )
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        frontier = []
        for x, y in sorted(zip(xs, ys)):
            if not frontier or y < frontier[-1][1]:
                frontier.append((x, y))
        ax.plot(*zip(*frontier), color="#93999e", lw=0.7, zorder=1)
        ax.set_xlim(min(xs) - max(np.ptp(xs) * 0.30, 0.025), max(xs) + max(np.ptp(xs) * 0.30, 0.025))
        ax.set_ylim(min(ys) - np.ptp(ys)*0.38, max(ys) + np.ptp(ys)*0.24)
        ax.figure.canvas.draw()
        _place_direct_labels(ax, points)
        ax.annotate(
            "Better", xy=(0.035, 0.08), xytext=(0.22, 0.25),
            xycoords="axes fraction", textcoords="axes fraction",
            arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 0.8},
            ha="center", va="center", fontsize=6.2,
        )
        ax.set_title(f"{outcome.title()} · Precision–robustness frontier")
        ax.set_xlabel(r"Worst-case null $\mathrm{RMSE}$, S1–S4 $\downarrow$")
        ax.set_ylabel(r"Agreement null $\mathrm{RMSE}$, I $\downarrow$")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune="lower"))
        _panel_label(ax, f"({chr(ord('a') + col)})")

    borrow_methods = ["ps_uip_psonly", "rps_uip"]
    for col, outcome in enumerate(OUTCOMES):
        ax = axes[1, col]
        x = np.arange(len(SCENARIOS))
        width = 0.36
        groups = []
        for index, method in enumerate(borrow_methods):
            style = STYLES[method]
            values = [_borrow_value(primary, outcome, method, scenario) for scenario in SCENARIOS]
            bars = ax.bar(
                x + (index - 0.5) * width, values, width, color=style.color,
                hatch=style.hatch, edgecolor="#29343C", linewidth=0.45,
                zorder=style.zorder,
            )
            groups.append((bars, values))
        ymax = max(320.0, max(value for _, values in groups for value in values) * 1.23)
        ax.set_ylim(0, ymax)
        for bars, values in groups:
            for bar, value in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2, value + ymax * 0.018,
                    "0" if abs(value) < 0.05 else f"{value:.1f}",
                    ha="center", va="bottom", fontsize=5.2,
                    rotation=90, clip_on=False,
                )
        ax.axhline(300, color="#303030", linestyle="--", linewidth=0.85)
        ax.set_title(f"{outcome.title()} · Mean null borrowed units $\\bar M_0$")
        ax.set_xticks(x, SCENARIOS)
        ax.set_ylabel(r"Mean borrowed units $\bar M_0$")
        _panel_label(ax, f"({chr(ord('c') + col)})")
    handles = [
        Patch(facecolor=STYLES[m].color, edgecolor="#29343C", hatch=STYLES[m].hatch, label=STYLES[m].label)
        for m in borrow_methods
    ]
    handles.append(Line2D([], [], color="#303030", linestyle="--", label="Full-borrow UIP cap (300)"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, columnspacing=1.2, handletextpad=0.5, borderaxespad=0)
    _save_figure(fig, "fig_pareto_borrow", docs, previews)


def _app_value(summary, outcome, method, ddi_sources, column):
    rows = summary[
        (summary.outcome == outcome) & (summary.method == method)
        & (summary.ddi_sources == ddi_sources)
    ]
    if len(rows) != 1:
        raise ValueError(f"Expected one ACTG row for {outcome}/{method}/{ddi_sources}")
    return float(rows.iloc[0][column])


def _source_summary(raw, outcome):
    rows = raw[(raw.outcome == outcome) & (raw.method == "rps_uip") & (raw.ddi_sources == 1)]
    if rows.empty:
        raise ValueError(f"ACTG raw results are missing {outcome}/rps_uip/1-ddI rows")
    ddi = rows.ddi_units.to_numpy(float)
    zdv = rows.zdv_units.to_numpy(float) if "zdv_units" in rows else np.maximum(rows.M.to_numpy(float) - ddi, 0)
    medians = np.array([np.median(ddi), np.median(zdv)])
    lows = medians - np.array([np.quantile(ddi, 0.25), np.quantile(zdv, 0.25)])
    highs = np.array([np.quantile(ddi, 0.75), np.quantile(zdv, 0.75)]) - medians
    return medians, lows, highs


def figure_application(summary: pd.DataFrame, raw: pd.DataFrame, docs: Path, previews: Path | None = None) -> None:
    _require_columns(summary, {"outcome", "method", "ddi_sources", "mae", "D"}, "application summary")
    _require_columns(raw, {"outcome", "method", "ddi_sources", "ddi_units", "M"}, "application raw")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.925, bottom=0.18, hspace=0.56, wspace=0.27)
    colors = ["#587A9A", "#C66B4E"]
    hatches = ["", "//"]
    x = np.arange(len(APP_METHODS))
    width = 0.42
    labels = ["Full-borrow\nUIP", "PS-PP", "Adaptive\nmixture", "PS-UIP", "rPS-UIP"]
    for panel, outcome in enumerate(OUTCOMES):
        ax = axes[0, panel]
        values_all = []
        for index, count in enumerate((1, 2)):
            values = [_app_value(summary, outcome, method, count, "mae") for method in APP_METHODS]
            values_all.extend(values)
            ax.bar(
                x + (index - 0.5) * width, values, width, color=colors[index],
                hatch=hatches[index], edgecolor="#26343D", linewidth=0.45,
            )
        reference = _app_value(summary, outcome, "no_borrowing", 1, "mae")
        ax.set_ylim(0, max(reference, *values_all) * 1.27)
        ax.axhline(reference, color="#252525", linestyle="--", linewidth=1, zorder=4)
        # Keep the key above the tallest bar even when the baseline crosses bars.
        ax.plot([0.50, 0.59], [0.91, 0.91], transform=ax.transAxes,
                color="#252525", linestyle="--", linewidth=1)
        ax.text(0.61, 0.91, f"No borrowing {reference:.3f}", transform=ax.transAxes,
                ha="left", va="center", fontsize=6.8)
        ax.set_title(
            (outcome.title() if panel == 0 else "Binary (cd420 > 350)")
            + r" MAE · $\downarrow$ Lower is better"
        )
        ax.set_ylabel(r"$|\hat\theta-\theta^\star|$")
        ax.set_xticks(x, labels)
        _panel_label(ax, f"({chr(ord('a') + panel)})")
    ax = axes[1, 0]
    outcome_colors = ["#2F4F4F", "#B5C2CC"]
    for index, outcome in enumerate(OUTCOMES):
        values = [_app_value(summary, outcome, method, 2, "D") for method in APP_METHODS]
        bars = ax.bar(
            x + (index - 0.5) * width, values, width, color=outcome_colors[index],
            hatch=hatches[index], edgecolor="#26343D", linewidth=0.45,
        )
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=5.6)
    ax.margins(y=0.18)
    ax.set_title(r"Paired stability $D$ · $\downarrow$ Lower is better")
    ax.set_ylabel(r"$D=30^{-1}\sum |\hat\theta_{\rm 2-ddI}-\hat\theta_{\rm 1-ddI}|$")
    ax.set_xticks(x, labels)
    _panel_label(ax, "(c)")
    ax = axes[1, 1]
    positions = np.arange(2)
    source_colors = ["#B87583", "#7291A6"]
    source_hatches = ["xx", ".."]
    source_labels = ["Conflicting ddI", "Compatible ZDV"]
    for source in range(2):
        medians, lows, highs = [], [], []
        for outcome in OUTCOMES:
            center, low, high = _source_summary(raw, outcome)
            medians.append(center[source])
            lows.append(low[source])
            highs.append(high[source])
        ax.bar(
            positions + (-0.19 if source == 0 else 0.19), medians, 0.36,
            color=source_colors[source], hatch=source_hatches[source],
            edgecolor="#26343D", linewidth=0.45,
            yerr=np.vstack([lows, highs]),
            error_kw={"elinewidth": 0.8, "capsize": 2, "capthick": 0.8},
        )
    ax.set_title("Borrowed units by source · Median and IQR")
    ax.set_ylabel("Borrowed units")
    ax.set_xticks(positions, ["Continuous", "Binary"])
    _panel_label(ax, "(d)")
    for center, palette, patterns, names in [
        (0.12, colors, hatches, ["1-ddI", "2-ddI"]),
        (0.445, outcome_colors, hatches, ["Continuous (SD)", "Binary (log-odds)"]),
        (0.817, source_colors, source_hatches, source_labels),
    ]:
        handles = [
            Patch(facecolor=color, edgecolor="#26343D", hatch=hatch, label=name)
            for color, hatch, name in zip(palette, patterns, names)
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(center, 0.025),
                   ncol=2, columnspacing=1, handletextpad=0.45, borderaxespad=0, fontsize=7)
    _save_figure(fig, "fig_application", docs, previews)


ARCHITECTURE_TEX = r"""\documentclass[tikz,border=3pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath}
\usetikzlibrary{arrows.meta,positioning}
\definecolor{ink}{HTML}{243746}
\definecolor{stageone}{HTML}{EAF2F8}
\definecolor{stagetwo}{HTML}{FDF2E6}
\definecolor{stagethree}{HTML}{E8F5EF}
\begin{document}
\begin{tikzpicture}[
 font=\sffamily\fontsize{8.15}{9.8}\selectfont,node distance=8mm,
 box/.style={rounded corners=2.5pt,draw=ink!65,line width=.65pt,minimum width=39mm,
 minimum height=51mm,text width=35mm,align=center,inner sep=2mm},
 flow/.style={-{Stealth[length=4pt]},draw=ink,line width=.8pt}]
\node[box,fill=stageone] (s1) {\textcolor{ink}{\textbf{Stage 1}}\\[-1pt]
 \textbf{Entropy Balancing and Sandwich Estimation}\\[5pt]
 Current controls $(Z_i=0)$ and\\historical source $k$\\[4pt]
 Entropy-balancing weights $q_{ik}$\\[3pt]
 HC3 or penalized sandwich\\$(\hat\alpha_k,\hat s_k)$\\[3pt]
 Overlap $r_k$ and effective\\size $m_k$};
\node[box,fill=stagetwo,right=of s1] (s2) {\textcolor{ink}{\textbf{Stage 2}}\\[-1pt]
 \textbf{Conflict-Screened Pooled Discount}\\[5pt]
 Current-control reference\\$(\hat\mu_0,\hat s_0)$\\[4pt]
 Source conflict $T_k$\\Pooled conflict $T_g$\\[4pt]
 $\rho_k^\star=\min\{\rho_k,\rho_g\}$};
\node[box,fill=stagethree,right=of s2] (s3) {\textcolor{ink}{\textbf{Stage 3}}\\[-1pt]
 \textbf{Precision Cap and Final Analysis}\\[5pt]
 Capped source precision\\and borrowed units $M_k$\\[4pt]
 Prior on the control\\intercept $\beta_0$\\[2pt]
 Gaussian PS-UIP\\[1pt]
 or Student-$t_3$ rPS-UIP\\[4pt]
 Current-trial likelihood\\$\Longrightarrow$ posterior for $\theta$};
\draw[flow] (s1) -- (s2); \draw[flow] (s2) -- (s3);
\draw[flow] ([yshift=8mm]s1.north west) -- node[above=1.5pt,align=center]
 {Treatment arm $Z_i=1$ enters the final analysis only} ([yshift=8mm]s3.north east) -- (s3.north east);
\end{tikzpicture}
\end{document}
"""


def figure_architecture(docs: Path, previews: Path | None = None) -> None:
    figures = docs / "figures"
    previews = previews or docs / "_preview_bw"
    figures.mkdir(parents=True, exist_ok=True)
    previews.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="psuip_arch_") as temp_name:
        temp = Path(temp_name)
        tex = temp / "fig_architecture.tex"
        tex.write_text(ARCHITECTURE_TEX, encoding="utf-8")
        result = subprocess.run(
            ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "-file-line-error", f"-output-directory={temp}", str(tex.resolve())],
            cwd=temp, capture_output=True, text=True, check=False,
        )
        log = result.stdout + "\n" + result.stderr
        forbidden = ["font substitution", "Font Warning", "Overfull \\hbox", "Overfull \\vbox"]
        if result.returncode or any(token.lower() in log.lower() for token in forbidden):
            raise RuntimeError("Architecture compilation failed:\n" + "\n".join(log.splitlines()[-40:]))
        pdf = figures / "fig_architecture.pdf"
        pdf.write_bytes((temp / "fig_architecture.pdf").read_bytes())
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is required for architecture PNG export") from exc
    png = figures / "fig_architecture.png"
    with fitz.open(pdf) as document:
        page = document[0]
        stages = [v["rect"] for v in page.get_drawings() if v["rect"].height > 100]
        if len(stages) != 3 or any(a.intersects(b) for a,b in zip(stages, stages[1:])):
            raise RuntimeError("Architecture stage collision")
        for word in page.get_text("words"):
            box = fitz.Rect(word[:4])
            if box.y1 < min(r.y0 for r in stages) - 15:
                continue
            if not any(r.contains(box) for r in stages):
                raise RuntimeError(f"Architecture label outside its stage: {word}")
        document[0].get_pixmap(dpi=300, alpha=False).save(png)
    with Image.open(png) as image:
        image.convert("L").save(previews / png.name, dpi=(300, 300))


# Manuscript tables
SENS_SCENARIOS = ("I", "R2", "S1", "S2", "S3", "S4")

METHODS = {
    "no_borrowing": "No borrowing",
    "pooling": "Pooling",
    "standard_uip": "Full-borrow UIP",
    "ps_power_prior": "Fixed-budget PS-PP",
    "no_ps": "No-PS UIP",
    "ps_sam": "Matched adaptive mixture",
    "ps_uip_c": "PS-UIP",
    "ps_uip_psonly": r"rPS-UIP ($\rho_k$ only)",
    "rps_uip": "rPS-UIP",
}
PRIMARY = (
    "no_borrowing",
    "standard_uip",
    "ps_power_prior",
    "ps_sam",
    "rps_uip",
)
SECOND_CELL = (
    "no_borrowing",
    "standard_uip",
    "ps_power_prior",
    "ps_sam",
    "ps_uip_c",
    "rps_uip",
)
COMPONENT = ("no_ps", "ps_uip_c", "ps_uip_psonly", "rps_uip")
SETTINGS = (
    ("no_borrowing", "No borrowing"),
    ("c0.5", r"Exponential, $c=0.5$"),
    ("default", r"Default, $c=1$"),
    ("c2.0", r"Exponential, $c=2$"),
    ("invT", r"Reciprocal, $1/\max(1,T)$"),
    ("model", "Model variance"),
    ("odds", "Odds transport"),
    ("uncapped", "No precision cap"),
)

TABLE_NAMES = (
    "tab_oc_continuous.tex",
    "tab_oc_binary.tex",
    "tab_component.tex",
    "si_tab_full_continuous.tex",
    "si_tab_full_binary.tex",
    "si_tab_secondcell.tex",
    "si_tab_sensitivity.tex",
    "si_tab_calibrated.tex",
    "si_tab_mcmc.tex",
    "si_tab_actg.tex",
)


def _read(results: Path, *stems: str) -> pd.DataFrame | None:
    for stem in stems:
        path = results / (stem if stem.endswith(".csv") else f"{stem}.csv")
        if path.is_file():
            return pd.read_csv(path)
    return None


def _col(frame: pd.DataFrame, *names: str) -> str | None:
    return next((name for name in names if name in frame.columns), None)


def _escape(value: object) -> str:
    text = str(value)
    for old, new in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("#", r"\#"),
        ("_", r"\_"),
    ):
        text = text.replace(old, new)
    return text


def _num(value: object, digits: int = 3, dash: str = "--") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return dash
    if not np.isfinite(number):
        return dash
    if abs(number) < 0.5 * 10 ** (-digits):
        number = 0.0
    return f"{number:.{digits}f}"


def _rate_mcse(row: pd.Series) -> str:
    rate = float(row["decision"])
    if "decision_mcse" in row and pd.notna(row["decision_mcse"]):
        mcse = float(row["decision_mcse"])
    else:
        n = max(float(row.get("R", np.nan)), 1.0)
        mcse = math.sqrt(max(rate * (1.0 - rate), 0.0) / n)
    return f"{_num(rate)} ({_num(mcse)})"


def _row(values: Iterable[object]) -> str:
    return " & ".join(str(value) for value in values) + r" \\"


def _fragment(columns: str, body: Sequence[str], size: str = "scriptsize") -> str:
    return "\n".join(
        (
            rf"\begingroup\{size}\setlength{{\tabcolsep}}{{0.4pt}}%",
            rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{columns}@{{}}}}",
            r"\toprule",
            *body,
            r"\bottomrule",
            r"\end{tabular*}",
            r"\endgroup",
            "",
        )
    )


def _pending(study: str) -> str:
    return _fragment(
        "l",
        (
            _row(("Status",)),
            r"\midrule",
            _row((rf"Production output unavailable: \texttt{{{_escape(study)}}}",)),
        ),
        "footnotesize",
    )


def _write(tables: Path, name: str, text: str) -> Path:
    path = tables / name
    path.write_text(text, encoding="utf-8")
    return path


def _pairs(frame: pd.DataFrame, outcome: str, scenario: str, method: str):
    group = frame[
        (frame["outcome"] == outcome)
        & (frame["scenario"].astype(str) == str(scenario))
        & (frame["method"] == method)
    ].sort_values("theta_true")
    if len(group) < 2:
        return None
    null = group[group["theta_true"].abs() < 1e-10]
    alt = group[group["theta_true"] > 0]
    if null.empty or alt.empty:
        return None
    return null.iloc[0], alt.iloc[0]


def _primary_table(frame: pd.DataFrame, outcome: str) -> str:
    body = [
        _row(
            (
                "Scenario",
                "Method",
                "Type I (MCSE)",
                "Alt. rej.",
                r"$\mathrm{Cov}_0$",
                r"$\mathrm{Cov}_+$",
                r"$\mathrm{Bias}_0$",
                r"$\mathrm{RMSE}_0$",
                r"$\mathrm{RMSE}_+$",
                r"$\bar M_0$",
            )
        ),
        _row(
            (
                "",
                "",
                r"$\to0.05$",
                r"$\uparrow^{*}$",
                r"$\to0.95$",
                r"$\to0.95$",
                r"$\to0$",
                r"$\downarrow$",
                r"$\downarrow$",
                "",
            )
        ),
        r"\midrule",
    ]
    for scenario in SCENARIOS:
        used = False
        for method in PRIMARY:
            pair = _pairs(frame, outcome, scenario, method)
            if pair is None:
                continue
            null, alt = pair
            body.append(
                _row(
                    (
                        scenario if not used else "",
                        METHODS[method],
                        _rate_mcse(null),
                        _num(alt["decision"]),
                        _num(null["coverage"]),
                        _num(alt["coverage"]),
                        _num(null["bias"]),
                        _num(null["rmse"]),
                        _num(alt["rmse"]),
                        _num(null["mean_M"], 1),
                    )
                )
            )
            used = True
        if used and scenario != SCENARIOS[-1]:
            body.append(r"\addlinespace")
    return _fragment("ll" + "r" * 8, body, "scriptsize")


def _component_table(frame: pd.DataFrame) -> str:
    body = [
        _row(("", "", r"\multicolumn{4}{c}{Continuous}", r"\multicolumn{4}{c}{Binary}")),
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
        _row(
            ("Scenario", "Method")
            + ("Type I (MCSE)", "Alt. rej.", r"$\mathrm{Cov}_0$", r"$\mathrm{RMSE}_0$") * 2
        ),
        r"\midrule",
    ]
    for scenario in ("I", "R1", "R2", "S1", "S3", "S4"):
        used = False
        for method in COMPONENT:
            values: list[str] = []
            complete = True
            for outcome in OUTCOMES:
                pair = _pairs(frame, outcome, scenario, method)
                if pair is None:
                    complete = False
                    break
                null, alt = pair
                values.extend(
                    (_rate_mcse(null), _num(alt.decision), _num(null.coverage), _num(null.rmse))
                )
            if complete:
                body.append(_row((scenario if not used else "", METHODS[method], *values)))
                used = True
        if used and scenario != "S4":
            body.append(r"\addlinespace")
    if len(body) == 4:
        body.append(_row((r"\multicolumn{10}{l}{Component rows unavailable in current output.}",)))
    return _fragment("ll" + "r" * 8, body, "scriptsize")


def _full_primary_table(frame: pd.DataFrame, outcome: str) -> str:
    body = [
        _row(
            (
                "Scen.",
                "Method",
                "Type I (MCSE)",
                "Alt. rej.",
                r"$\mathrm{Cov}_0$",
                r"$\mathrm{Cov}_+$",
                r"$\mathrm{Bias}_0$",
                r"$\mathrm{Bias}_+$",
                r"$\mathrm{RMSE}_0$",
                r"$\mathrm{RMSE}_+$",
                r"$\bar M_0$",
                r"$\bar M_+$",
            )
        ),
        r"\midrule",
    ]
    body.append(rf"\multicolumn{{12}}{{l}}{{\textit{{{outcome.title()}}}}} \\")
    for scenario in SCENARIOS:
        used = False
        for method in METHODS:
            pair = _pairs(frame, outcome, scenario, method)
            if pair is None:
                continue
            null, alt = pair
            body.append(
                _row(
                    (
                        scenario if not used else "",
                        METHODS[method],
                        _rate_mcse(null),
                        _num(alt.decision),
                        _num(null.coverage),
                        _num(alt.coverage),
                        _num(null.bias),
                        _num(alt.bias),
                        _num(null.rmse),
                        _num(alt.rmse),
                        _num(null.mean_M, 1),
                        _num(alt.mean_M, 1),
                    )
                )
            )
            used = True
        if used:
            body.append(r"\addlinespace[1pt]")
    return _fragment("ll" + "r" * 10, body, "tiny")


def _second_cell_table(frame: pd.DataFrame) -> str:
    metrics = ("Type I (MCSE)", "Alt. rej.", r"$\mathrm{Cov}_0$", r"$\mathrm{Cov}_+$", r"$\mathrm{RMSE}_0$")
    body = [
        _row(("", "", r"\multicolumn{5}{c}{Continuous}", r"\multicolumn{5}{c}{Binary}")),
        r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
        _row(("Scen.", "Method", *metrics, *metrics)),
        r"\midrule",
    ]
    scenarios = tuple(s for s in SCENARIOS if s != "S5")
    for scenario in scenarios:
        used = False
        for method in SECOND_CELL:
            values: list[str] = []
            complete = True
            for outcome in OUTCOMES:
                pair = _pairs(frame, outcome, scenario, method)
                if pair is None:
                    complete = False
                    break
                null, alt = pair
                values.extend(
                    (
                        _rate_mcse(null),
                        _num(alt.decision),
                        _num(null.coverage),
                        _num(alt.coverage),
                        _num(null.rmse),
                    )
                )
            if complete:
                body.append(_row((scenario if not used else "", METHODS[method], *values)))
                used = True
        if used and scenario != scenarios[-1]:
            body.append(r"\addlinespace")
    return _fragment("ll" + "r" * 10, body, "tiny")


def _sensitivity_table(frame: pd.DataFrame) -> str:
    method_col = "setting" if "setting" in frame.columns else "method"
    metrics = ("Type I", "Alt. rej.", r"$\mathrm{Cov}_0$", r"$\mathrm{RMSE}_0$")
    body = [
        _row(("Scen.", "Setting", r"\multicolumn{4}{c}{Continuous}", r"\multicolumn{4}{c}{Binary}")),
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
        _row(("", "", *metrics, *metrics)),
        r"\midrule",
    ]
    for scenario in SENS_SCENARIOS:
        used = False
        for key, label in SETTINGS:
            values: list[str] = []
            complete = True
            for outcome in OUTCOMES:
                subset = frame[
                    (frame.outcome == outcome)
                    & (frame.scenario.astype(str) == scenario)
                    & (frame[method_col] == key)
                ].sort_values("theta_true")
                null = subset[subset.theta_true.abs() < 1e-10]
                alt = subset[subset.theta_true > 0]
                if null.empty or alt.empty:
                    complete = False
                    break
                a, b = null.iloc[0], alt.iloc[0]
                values.extend((_num(a.decision), _num(b.decision), _num(a.coverage), _num(a.rmse)))
            if complete:
                body.append(_row((scenario if not used else "", label, *values)))
                used = True
        if used and scenario != SENS_SCENARIOS[-1]:
            body.append(r"\addlinespace")
    return _fragment("ll" + "r" * 8, body, "scriptsize")


def _cutoff(value: float) -> str:
    count = round(value * 600)
    if not 0 <= count <= 600 or abs(count / 600 - value) >= 1e-6:
        raise ValueError(f"Cutoff {value} is off the 600-draw grid")
    return f"{count}/600 ({value:.3f})"


def _calibrated_table(frame: pd.DataFrame) -> str:
    scenario_col = _col(frame, "scenario", "test_scenario")
    method_col = _col(frame, "method", "estimator")
    rule_col = _col(frame, "calibration", "calibration_rule", "threshold_rule", "null_set")
    threshold_col = _col(frame, "c_alpha", "threshold", "calibrated_threshold")
    rejection_col = _col(frame, "rejection", "rejection_rate", "decision", "test_rejection")
    if not all((scenario_col, method_col, threshold_col, rejection_col)):
        return _pending("psuipc_calibrated_oc.csv (unrecognized schema)")
    rules = list(dict.fromkeys(frame[rule_col].astype(str))) if rule_col else ["calibrated"]
    calibration_i_col = _col(frame, "calibration_I_rejection", "calibration_i_rejection")
    calibration_drift_col = _col(frame, "calibration_drift_rejection")
    body = [
        _row(
            (
                "Endpoint",
                "Calibration",
                "Scenario",
                "Method",
                r"$c_\alpha$",
                "Cal. I",
                "Cal. drift",
                "Type I",
                "Alt. rej.",
            )
        ),
        r"\midrule",
    ]
    for outcome in OUTCOMES:
        for rule in rules:
            part = frame[frame.outcome == outcome]
            if rule_col:
                part = part[part[rule_col].astype(str) == rule]
            for scenario in ("I", "R2", "S1", "S3", "S4"):
                for method in ("no_borrowing", "ps_power_prior", "ps_sam", "rps_uip"):
                    rows = part[
                        (part[scenario_col].astype(str) == scenario)
                        & (part[method_col] == method)
                    ]
                    if rows.empty:
                        continue
                    null = rows[rows.theta_true.abs() < 1e-10] if "theta_true" in rows else rows.iloc[:1]
                    alt = rows[rows.theta_true > 0] if "theta_true" in rows else rows.iloc[:0]
                    if null.empty:
                        continue
                    item = null.iloc[0]
                    body.append(
                        _row(
                            (
                                outcome.title(),
                                {"agreement_I": "Agreement", "worst_case": "Worst case"}.get(rule, _escape(rule)),
                                scenario,
                                METHODS[method],
                                _cutoff(item[threshold_col]),
                                _num(item[calibration_i_col]) if calibration_i_col else "--",
                                _num(item[calibration_drift_col]) if calibration_drift_col else "--",
                                _num(item[rejection_col]),
                                _num(alt.iloc[0][rejection_col]) if not alt.empty else "--",
                            )
                        )
                    )
            body.append(r"\addlinespace")
    return _fragment("llll" + "r" * 5, body, "tiny")


def _mcmc_table(audit: pd.DataFrame, primary: pd.DataFrame) -> str:
    scenario_col = _col(audit, "scenario", "production_scenario")
    outcome_col = _col(audit, "outcome", "endpoint")
    rhat_col = _col(audit, "rhat", "rhat_rank", "split_rhat", "max_rhat")
    bulk_col = _col(audit, "ess_bulk", "bulk_ess", "min_ess_bulk")
    tail_col = _col(audit, "ess_tail", "tail_ess", "min_ess_tail")
    diff_col = _col(audit, "abs_theta_mean_difference", "theta_mean_difference")
    agree_col = _col(audit, "decision_agreement", "decision_agree", "agreement")
    if not all((scenario_col, outcome_col, rhat_col, bulk_col, tail_col, diff_col, agree_col)):
        return _pending("psuipc_mcmc_audit.csv (unrecognized schema)")
    body = [
        r"\multicolumn{7}{l}{Four-chain long-run audit} \\",
        _row(
            (
                "Endpoint",
                "Scenario",
                r"Max $\widehat R$",
                "Min bulk ESS",
                "Min tail ESS",
                r"Max $|\Delta\hat\theta|$",
                "Decision agreement",
            )
        ),
        r"\midrule",
    ]
    combinations = [(outcome, scenario) for outcome in OUTCOMES for scenario in SCENARIOS]
    for outcome, scenario in combinations:
        group = audit[
            (audit[outcome_col].astype(str) == outcome)
            & (audit[scenario_col].astype(str) == scenario)
        ]
        fits = group[group.record_type == "audit_fit"] if "record_type" in group else group
        if fits.empty:
            continue
        body.append(
            _row(
                (
                    outcome.title(),
                    scenario,
                    _num(fits[rhat_col].max()) if not fits.empty else "--",
                    _num(fits[bulk_col].min(), 0) if not fits.empty else "--",
                    _num(fits[tail_col].min(), 0) if not fits.empty else "--",
                    _num(fits[diff_col].abs().max()) if not fits.empty else "--",
                    _num(fits[agree_col].astype(float).mean()) if not fits.empty else "--",
                )
            )
        )
    body.append(r"\midrule")
    for label, selection in (("Prespecified","prespecified"),("Boundary","boundary"),("All","all")):
        fits = audit[audit.record_type == "audit_fit"]
        if selection != "all":
            fits = fits[fits.selection == selection]
        body.append(_row((label, f"{len(fits)} fits", _num(fits.rhat.max(),4),
                          _num(fits.ess_bulk.min(),0), _num(fits.ess_tail.min(),0),
                          _num(fits[diff_col].abs().max(),4),
                          f"{int(fits.decision_agreement.sum())}/{len(fits)}")))
    audit_block = _fragment("ll" + "r" * 5, body)
    prod = primary.loc[primary.method == "rps_uip"]
    keys = ["outcome", "scenario", "theta_true", "idx"]
    metrics = ["rhat", "ess_bulk", "n_excluded_fit", "fallback_no_borrow"]
    if prod.empty or prod.duplicated(keys).any() or prod[metrics].isna().any().any():
        raise ValueError("Missing or duplicate primary rPS-UIP diagnostics")
    body = [
        r"\multicolumn{8}{l}{Primary production fits for rPS-UIP} \\",
        _row(("Endpoint", "Scenario", "Fits", r"$\widehat R>1.01$", r"Max $\widehat R$",
              "Min bulk ESS", "Historical exclusions", "Whole-fit fallbacks")),
        r"\midrule",
    ]
    # Count each historical regression only in its rPS-UIP fit.
    for outcome, scenario in combinations + [("All", "All")]:
        group = prod
        if outcome == "All":
            body.append(r"\midrule")
        else:
            group = prod[(prod.outcome == outcome) & (prod.scenario == scenario)]
            if group.empty:
                raise ValueError(f"Missing primary fits for {outcome} {scenario}")
        body.append(_row((outcome.title(), scenario, f"{len(group):,}",
                          f"{(group.rhat > 1.01).sum():,}", _num(group.rhat.max(), 6),
                          _num(group.ess_bulk.min(), 6), int(group.n_excluded_fit.sum()),
                          int(group.fallback_no_borrow.sum()))))
    return audit_block + r"\par\smallskip" + _fragment("ll" + "r" * 6, body)


def _actg_table(summary: pd.DataFrame, representative: pd.DataFrame | None) -> str:
    body = [
        r"\multicolumn{9}{l}{\textit{Thirty-partition summary}} \\",
        _row(
            (
                "Endpoint",
                "Method",
                "ddI",
                "MAE",
                r"95\% EB width",
                r"Paired $D$",
                "ddI units",
                r"Total $M$",
                "Splits",
            )
        ),
        r"\midrule",
    ]
    for _, row in summary.sort_values(["outcome", "method", "ddi_sources"]).iterrows():
        method = METHODS.get(str(row.method), _escape(row.method))
        ddi = f"{_num(row.ddi_median, 1)} ({_num(row.ddi_q1, 1)}, {_num(row.ddi_q3, 1)})"
        total = f"{_num(row.M_median, 1)} ({_num(row.M_q1, 1)}, {_num(row.M_q3, 1)})"
        body.append(
            _row(
                (
                    str(row.outcome).title(),
                    method,
                    int(row.ddi_sources),
                    _num(row.mae),
                    _num(row.width),
                    _num(row.D),
                    ddi,
                    total,
                    int(row.splits),
                )
            )
        )
    if representative is not None and not representative.empty:
        summary_block = _fragment("ll" + "r" * 7, body, "tiny")
        body = [r"\multicolumn{10}{l}{\textit{Illustrative partition per-source diagnostics}} \\"]
        source_col = _col(representative, "source", "source_label", "label", "k")
        requested = (
            ("m_k", "m"),
            ("r_k", "r"),
            ("rho_k", "rho"),
            ("rho_star", "rho_k_star"),
            ("units", "M_k"),
            ("precision", "P_k"),
            ("unit_share", "w_k"),
            ("precision_share", "lambda_k"),
        )
        columns = [(names[0], _col(representative, *names)) for names in requested]
        columns = [(label, col) for label, col in columns if col]
        labels = {
            "m_k": r"$m_k$",
            "r_k": r"$r_k$",
            "rho_k": r"$\rho_k$",
            "rho_star": r"$\rho_k^\star$",
            "units": r"$M_k$",
            "precision": r"$P_k$",
            "unit_share": r"$w_k$",
            "precision_share": r"$\lambda_k$",
        }
        body.append(
            _row(
                ("Endpoint", "Source", *(labels[label] for label, _ in columns), *([""] * (8 - len(columns))))
            )
        )
        for _, row in representative.iterrows():
            source = row[source_col] if source_col else row.name
            values = [
                _num(row[col], 4 if label in ("rho_k", "rho_star") and 0 < row[col] < 0.001 else 3)
                for label, col in columns
            ]
            body.append(
                _row(
                    (
                        str(row.get("outcome", "")).title(),
                        _escape(source),
                        *values,
                        *([""] * (8 - len(values))),
                    )
                )
            )
        return summary_block + r"\par\smallskip" + _fragment("ll" + "r" * 8, body, "tiny")
    return _fragment("ll" + "r" * 7, body, "tiny")


def verify_elsarticle(paths: Sequence[Path]) -> None:
    """Compile every fragment under elsarticle and reject horizontal overflow."""

    engine = shutil.which("pdflatex")
    if engine is None:
        raise RuntimeError("pdflatex is required for elsarticle table verification")
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="psuipc-tables-") as temp_name:
        temp = Path(temp_name)
        for index, path in enumerate(paths):
            source = "\n".join(
                (
                    r"\documentclass[final,3p,times,number,sort&compress]{elsarticle}",
                    r"\usepackage{booktabs,amsmath,array}",
                    r"\begin{document}",
                    r"\begin{table*}[p]\centering",
                    path.read_text(encoding="utf-8"),
                    r"\end{table*}\clearpage",
                    r"\end{document}",
                    "",
                )
            )
            tex = temp / f"verify_{index}.tex"
            tex.write_text(source, encoding="utf-8")
            completed = subprocess.run(
                (engine, "-halt-on-error", "-interaction=nonstopmode", tex.name),
                cwd=temp,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            log_path = tex.with_suffix(".log")
            log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else completed.stdout
            problems = []
            if completed.returncode:
                problems.append(f"pdflatex exit {completed.returncode}")
            if re.search(r"Overfull \\hbox", log):
                problems.append("overfull horizontal box")
            if "Float too large" in log or r"Overfull \vbox" in log:
                problems.append("vertical overflow")
            if problems:
                tail = "\n".join(log.splitlines()[-30:])
                failures.append(f"{path.name}: {', '.join(problems)}\n{tail}")
    if failures:
        raise RuntimeError("elsarticle verification failed\n" + "\n\n".join(failures))


def _build_tables(results: Path, docs: Path, app_dir: Path) -> list[Path]:
    """Generate all main-text and Supporting Information table fragments."""

    results = Path(results)
    docs = Path(docs)
    tables = docs / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    primary = _read(results, "psuipc_summary")
    second = _read(results, "psuipc_summary_nc60rh5")
    sensitivity = _read(results, "psuipc_sensitivity")
    calibrated = _read(results, "psuipc_calibrated_oc")
    audit = _read(results, "psuipc_mcmc_audit")
    application = _read(app_dir, "psuipc_application_summary")
    representative = _read(app_dir, "psuipc_application_rep")

    generated: list[Path] = []
    if primary is None:
        for outcome in OUTCOMES:
            generated.append(_write(tables, f"tab_oc_{outcome}.tex", _pending("psuipc_summary.csv")))
        generated.append(_write(tables, "tab_component.tex", _pending("psuipc_summary.csv")))
    else:
        for outcome in OUTCOMES:
            generated.append(_write(tables, f"tab_oc_{outcome}.tex", _primary_table(primary, outcome)))
        generated.append(_write(tables, "tab_component.tex", _component_table(primary)))

    for outcome in OUTCOMES:
        content = _full_primary_table(primary, outcome) if primary is not None else _pending("psuipc_summary.csv")
        generated.append(_write(tables, f"si_tab_full_{outcome}.tex", content))

    generated.append(
        _write(
            tables,
            "si_tab_secondcell.tex",
            _second_cell_table(second) if second is not None else _pending("psuipc_summary_nc60rh5.csv"),
        )
    )
    generated.append(
        _write(
            tables,
            "si_tab_sensitivity.tex",
            _sensitivity_table(sensitivity) if sensitivity is not None else _pending("psuipc_sensitivity.csv"),
        )
    )
    generated.append(
        _write(
            tables,
            "si_tab_calibrated.tex",
            _calibrated_table(calibrated) if calibrated is not None else _pending("psuipc_calibrated_oc.csv"),
        )
    )
    generated.append(
        _write(
            tables,
            "si_tab_mcmc.tex",
            _mcmc_table(audit, _read_csv(results, "primary_raw")) if audit is not None else _pending("psuipc_mcmc_audit.csv"),
        )
    )
    generated.append(
        _write(
            tables,
            "si_tab_actg.tex",
            _actg_table(application, representative) if application is not None else _pending("psuipc_application_summary.csv"),
        )
    )
    for path in generated:
        if "Production output unavailable" in path.read_text(encoding="utf-8"):
            raise ValueError(f"Missing data or schema mismatch for {path}")
    verify_elsarticle(generated)
    return generated


def build(results: Path, docs: Path, figures_only: bool = False, *,
          app_dir: Path | None = None, previews: Path | None = None) -> None:
    results = results.resolve()
    docs = docs.resolve()
    app_dir = app_dir or results
    primary = _read_csv(results, "summary")
    sweep = _read_csv(results, "sweep")
    app_summary = _read_csv(app_dir, "application_summary")
    app_raw = _read_csv(app_dir, "application_raw")
    figure_oc_tradeoff(primary, docs, previews)
    figure_sweep(sweep, docs, previews)
    figure_pareto_borrow(primary, docs, previews)
    figure_application(app_summary, app_raw, docs, previews)
    figure_architecture(docs, previews)
    if not figures_only:
        _build_tables(results, docs, app_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", "--outputs-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--docs-dir", "--out-dir", type=Path)
    parser.add_argument("--app-dir", type=Path)
    parser.add_argument("--bw-preview-dir", type=Path)
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    docs = args.docs_dir or DEFAULT_DOCS
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        build(args.results_dir, docs, figures_only=args.figures_only,
              app_dir=args.app_dir, previews=args.bw_preview_dir)
    print(f"Built paper assets in {docs.resolve()}")


if __name__ == "__main__":
    main()
