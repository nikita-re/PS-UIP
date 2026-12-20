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
from matplotlib.markers import MarkerStyle
from matplotlib.transforms import Bbox
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.text import Text
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "results"
DEFAULT_DOCS = ROOT / "paper_assets"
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
        "no_borrowing": MethodStyle("NB", "#595959", ":", "o", ".."),
        "pooling": MethodStyle("Pool", "#CC79A7", "-.", "v", "//"),
        "standard_uip": MethodStyle("UIP", "#32689B", "--", "s", r"\\"),
        "ps_power_prior": MethodStyle("PS-PP", "#B07A13", "-.", "^", "xx"),
        "no_ps": MethodStyle("NoPS-UIP", "#8C564B", ":", "P", "oo"),
        "ps_sam": MethodStyle("PS-AM", "#AD5034", ":", "X", "--"),
        "rps_uip_ebal": MethodStyle("rPS-UIP-EB", "#408695", ":", "v", "oo"),
        "rps_uip_nopart": MethodStyle(
            "rPS-UIP-Flat", "#7967A1", "--", "P", "++"
        ),
        "rps_uip": MethodStyle("rPS-UIP", "#007B65", "-", "D", "", 2.2, 10),
    }
)

OC_METHODS = ["no_borrowing", "standard_uip", "ps_power_prior", "ps_sam", "rps_uip"]
SWEEP_METHODS = ["standard_uip", "ps_power_prior", "ps_sam", "rps_uip"]
APP_METHODS = ["standard_uip", "ps_power_prior", "ps_sam", "rps_uip"]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9.0,
        "legend.fontsize": 9,
        "axes.titlesize": 10,
        "axes.titlepad": 7,
        "axes.labelsize": 9.5,
        "legend.frameon": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.edgecolor": "#3A3A3A",
        "axes.linewidth": 0.7,
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "both",
        "grid.color": "#DFE4EA",
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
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
        markeredgewidth=0.45, markersize=5.2,
        linestyle=style.linestyle if line else "none", linewidth=style.linewidth,
        label=style.label,
    )


def _shared_legend(fig, methods: list[str], line: bool = True, *, target=False, ncol=None):
    handles = [_style_handle(method, line) for method in methods]
    if target:
        handles.append(Line2D([], [], color="#303030", ls="--", lw=0.85, label="Target 0.05"))
    return fig.legend(
        handles=handles,
        loc="lower center", bbox_to_anchor=(0.5, 0.012),
        ncol=ncol or (len(handles) if len(handles) <= 5 else 3),
        fontsize=9.5, columnspacing=1.1, handletextpad=0.35,
        handlelength=2.35 if line else 0.8, borderaxespad=0,
    )


def _bbox(artist, renderer):
    try:
        box = artist.get_window_extent(renderer)
    except (AttributeError, TypeError, ValueError):
        return None
    if box is None or not np.isfinite(box.extents).all() or box.width <= 0 or box.height <= 0:
        return None
    return box


def _marker_boxes(ax):
    """Display bounds of series symbols, excluding error-bar caps."""
    for line in ax.lines:
        if line.get_marker() in (None, "None", "", "_", "|"):
            continue
        marker = MarkerStyle(line.get_marker())
        bounds = marker.get_path().get_extents(marker.get_transform())
        size = line.get_markersize() * ax.figure.dpi / 72
        centers = line.get_transform().transform(line.get_xydata())
        if line.get_markevery() is not None:
            centers = centers[line.get_markevery()]
        for x, y in centers:
            yield Bbox.from_extents(*(bounds.extents * size + [x, y, x, y])).padded(
                line.get_markeredgewidth() * ax.figure.dpi / 144
            )


def assert_no_overlaps(fig, name: str, renderer=None) -> None:
    """Enforce text separation and external shared legends."""
    if renderer is None:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
    legends = list(fig.legends)
    keys = {label for legend in legends for label in legend.get_texts()}
    failures = []
    texts = []
    # Locator objects retain ticks beyond the limits. Only check drawn ticks.
    hidden = set()
    for ax in fig.axes:
        bars = [bar for container in ax.containers if hasattr(container, "patches")
                for bar in container.patches if bar.get_visible()]
        for i, bar in enumerate(bars):
            box = bar.get_window_extent(renderer)
            if any(box.overlaps(other.get_window_extent(renderer)) for other in bars[:i]):
                failures.append(f"bars overlap in {ax.get_title()}")
        markers = list(_marker_boxes(ax))
        for i, mark in enumerate(markers):
            if any(mark.overlaps(other) for other in markers[:i]):
                failures.append(f"series markers overlap in {ax.get_title()}")
            if not ax.bbox.contains(*mark.min) or not ax.bbox.contains(*mark.max):
                failures.append(f"clipped marker in {ax.get_title()}")
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - 1e-10 <= tick.get_loc() <= hi + 1e-10:
                    hidden.update((tick.label1, tick.label2))
    for text in fig.findobj(Text):
        if text in hidden:
            continue
        if not text.get_visible() or not text.get_text().strip():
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
            if not fig.bbox.contains(*legend_box.min) or not fig.bbox.contains(*legend_box.max):
                failures.append("legend outside canvas")
            for other in legends[index + 1:]:
                if legend_box.overlaps(other.get_window_extent(renderer)):
                    failures.append("legend groups overlap")
            for ax in fig.axes:
                if legend_box.overlaps(ax.get_window_extent(renderer)):
                    failures.append("shared legend overlaps a plot axes")
            for text, box in texts:
                if text not in keys and box.overlaps(legend_box):
                    failures.append(f"legend intersects {text.get_text()}")
    # Draw just the data artists into a transparent, independent canvas.
    # This includes collections (bands, scatter and error bars) and strokes.
    from matplotlib.backends.backend_agg import RendererAgg
    mask = RendererAgg(int(fig.bbox.width), int(fig.bbox.height), fig.dpi)
    for ax in fig.axes:
        for artist in [*ax.lines, *ax.collections, *ax.patches]:
            if artist.get_visible():
                artist.draw(mask)
        for spine in ax.spines.values():
            spine.draw(mask)
    for legend in legends:
        for handle in legend.legend_handles:
            handle.draw(mask)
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
            xy = line.get_xydata()
            if line.get_markevery() is not None:
                xy = xy[line.get_markevery()]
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
    # PDF font metrics and coordinates differ from those on the Agg canvas.
    callback = fig.canvas.mpl_connect(
        "draw_event", lambda event: assert_no_overlaps(fig, pdf.name, event.renderer)
    )
    try:
        fig.savefig(pdf)
    finally:
        fig.canvas.mpl_disconnect(callback)
    # PyMuPDF is optional for release users. Check actual embedded font sizes
    # when available, including any small mathtext glyphs.
    try:
        import fitz
    except ImportError:
        print(f"{pdf.name}: PDF font audit skipped (PyMuPDF unavailable)")
    else:
        with fitz.open(pdf) as document:
            page = document[0]
            minimum = min(span["size"] for block in page.get_text("dict")["blocks"]
                          for line in block.get("lines", []) for span in line["spans"])
            font_floor = 9.0
            if not math.isclose(page.rect.width, 6.5 * 72, abs_tol=0.01) or minimum < font_floor:
                raise RuntimeError(f"{pdf.name}: width {page.rect.width} pt, minimum font {minimum} pt")
            print(f"{pdf.name}: 6.5 in wide, minimum font {minimum:.2f} pt")
    fig.savefig(png, dpi=300)
    with Image.open(png) as image:
        gray = image.convert("L")
        gray.save(previews / png.name, dpi=(300, 300))
        # Exact grayscale conversion preserves all checked pixel positions.
        with Image.open(previews / png.name) as preview:
            if preview.mode != "L" or preview.tobytes() != gray.tobytes():
                raise RuntimeError(f"{basename}: grayscale preview mismatch")
    print(f"{basename}: 0 layout overlaps (PDF, PNG, grayscale)")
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
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.6))
    fig.subplots_adjust(left=0.095, right=0.988, top=0.935, bottom=0.125, hspace=0.34, wspace=0.22)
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
                x = np.arange(len(SCENARIOS)) + (index - 2) * 0.185
                _, caps, _ = ax.errorbar(
                    x, rates,
                    yerr=np.maximum(0.0, np.vstack([rates - lower, upper - rates])),
                    fmt=style.marker, color=style.color, markersize=3.14,
                    markeredgecolor="white", markeredgewidth=0.5,
                    elinewidth=1.25, capsize=2.0, capthick=0.95, linewidth=0, zorder=style.zorder,
                )
                # Matplotlib applies markeredgewidth to caps after capthick.
                for cap in caps:
                    cap.set_markeredgewidth(.95)
            ax.set_xlim(-0.55, len(SCENARIOS) - 0.45)
            ax.set_xticks(range(len(SCENARIOS)), SCENARIOS)
            ax.set_ylabel("Rejection rate")
            if alternative:
                ax.set_title(f"({next(letters)}) {outcome.title()}: Alternative rejection")
                ax.set_ylim(-0.04, 1.05)
            else:
                ax.set_title(f"({next(letters)}) {outcome.title()}: Type I error")
                ax.axhline(0.05, color="#303030", linestyle="--", linewidth=0.85)
                visible = primary[
                    (primary.outcome == outcome) & (primary.theta_true == 0)
                    & primary.method.isin(OC_METHODS)
                ]
                _, upper = wilson_interval(visible.decision, visible.R)
                ax.set_ylim(-0.04, max(0.12, min(1.05, float(upper.max()) * 1.18)))
    _shared_legend(fig, OC_METHODS, line=False, ncol=5)
    _save_figure(fig, "fig_oc_tradeoff", docs, previews)


def figure_sweep(sweep: pd.DataFrame, docs: Path, previews: Path | None = None) -> None:
    _require_columns(sweep, {"outcome", "theta_true", "method", "delta", "R", "decision", "rmse"}, "sweep summary")
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.7))
    fig.subplots_adjust(left=0.109, right=0.985, top=0.92, bottom=0.245, hspace=0.37, wspace=0.39)
    for row, outcome in enumerate(OUTCOMES):
        for col in range(3):
            ax = axes[row, col]
            alternative = col == 2
            subset = sweep[(sweep.outcome == outcome) & ((sweep.theta_true > 0) == alternative)]
            curves = []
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
                curve, = ax.plot(
                    x, y, color=style.color, linestyle=style.linestyle,
                    marker=style.marker, markersize=3.8, markeredgecolor="white",
                    markeredgewidth=0.4, linewidth=style.linewidth, zorder=style.zorder,
                )
                curves.append(curve)
            if row == 0:
                ax.set_title(("Type I error", "Null RMSE", "Alternative rejection")[col])
            ax.set_xticks([-0.8, -0.4, 0, 0.4, 0.8])
            if row == 1:
                ax.set_xlabel(r"Control drift $\delta$")
            if col == 0:
                ax.set_ylabel(outcome.title())
                ax.axhline(0.05, color="#303030", linestyle="--", linewidth=0.85)
            if col in (0, 2):
                ax.set_ylim(-0.04, 1.05)
            # Keep every line vertex and interval. Rotate symbol priority
            # across drift values where several curves coincide.
            occupied = []
            selected = [[] for _ in curves]
            centers = [ax.transData.transform(line.get_xydata()) for line in curves]
            for j in range(max(map(len, centers))):
                for k in range(len(curves)):
                    i = (j + k) % len(curves)
                    if j >= len(centers[i]):
                        continue
                    point = centers[i][j]
                    if all(np.max(np.abs(point - other)) > 6 * fig.dpi / 72 for other in occupied):
                        selected[i].append(j)
                        occupied.append(point)
            for line, indices in zip(curves, selected):
                line.set_markevery(indices)
    _shared_legend(fig, SWEEP_METHODS, target=True)
    _save_figure(fig, "fig_sweep", docs, previews)


def figure_rpsuip_advantages(second_cell: pd.DataFrame, calibrated: pd.DataFrame,
                             primary_raw: pd.DataFrame,
                             docs: Path, previews: Path | None = None) -> None:
    agreement = calibrated.loc[
        (calibrated.calibration_rule == "worst_case")
        & (calibrated.test_scenario == "I") & (calibrated.theta_true > 0)
    ].set_index(["outcome", "method"], verify_integrity=True)["rejection"]
    null = second_cell.loc[second_cell.theta_true == 0].set_index(
        ["outcome", "scenario", "method"], verify_integrity=True
    )
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.7))
    fig.subplots_adjust(left=.095, right=.99, top=.94, bottom=.16,
                        wspace=.27, hspace=.36)
    for ax in axes.flat:
        ax.grid(False)
    reference = dict(color="#303030", linestyle="--", linewidth=.85, zorder=3)

    def fill(method):
        style = STYLES[method]
        return dict(facecolor=style.color, hatch=style.hatch, edgecolor="#29343C",
                    linewidth=.45)

    def bars(ax, method, x, values, width, *, digits=3, rotation=0, floor=0):
        ax.bar(x, values, width, **fill(method))
        for pos, value, base in zip(x, values, np.maximum(values, floor)):
            ax.annotate(f"{value:.{digits}f}", (pos, base), xytext=(0, 2.5),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=9, rotation=rotation)

    power, error = axes[0]
    centers = np.arange(2)
    baseline = np.array([agreement.loc[o, "no_borrowing"] for o in OUTCOMES])
    power.hlines(baseline, centers - .45, centers + .45, **reference)
    for i, method in enumerate(SWEEP_METHODS[1:]):
        values = np.array([agreement.loc[o, method] for o in OUTCOMES])
        # Lift labels that would cross the no-borrowing segment.
        bars(power, method, centers + (i - 1) * .29, values, .245,
             floor=np.where(baseline - values < .10, baseline, 0))
    power.set(title="(a) Calibrated agreement power", ylabel="Alternative rejection",
              xlim=(-.52, 1.52), ylim=(0, max(1.02, agreement.max() * 1.15)))
    power.set_xticks(centers, [o.title() for o in OUTCOMES])

    conflicts = [(o, sc) for o in OUTCOMES for sc in ("S3", "S4")]
    groups = np.arange(4)
    error.axhline(.05, **reference)
    for i, method in enumerate(SWEEP_METHODS):
        values = [null.at[(o, sc, method), "decision"] for o, sc in conflicts]
        bars(error, method, groups + (i - 1.5) * .24, values, .205,
             rotation=90, floor=.05)
    error.set(title="(b) Smaller-control conflict Type I error", ylabel="Type I error",
              xlim=(-.5, 3.5), ylim=(0, 1.4 * max(b.get_height() for b in error.patches)))
    error.set_xticks(groups, ["Cont. S3", "Cont. S4", "Bin. S3", "Bin. S4"])

    subset = primary_raw.loc[
        (primary_raw.theta_true == 0) & primary_raw.scenario.isin(["S4", "S5"])
        & primary_raw.method.isin(SWEEP_METHODS[1:])
    ]
    units = subset.groupby(["outcome", "method", "scenario"])[["u0", "u1", "u2"]].mean()
    for ax, letter, outcome in zip(axes[1], "cd", OUTCOMES):
        for i, method in enumerate(SWEEP_METHODS[1:]):
            s4 = units.loc[outcome, method, "S4"]
            s5 = units.loc[outcome, method, "S5"]
            values = [(s4.u0 + s4.u1) / 2, s4.u2, s5.u0, (s5.u1 + s5.u2) / 2]
            bars(ax, method, groups + (i - 1) * .29, values, .245, digits=1, rotation=90)
        ax.axvline(1.5, color="#CCCCCC", ls=":", lw=.8)
        ax.set(title=f"({letter}) {outcome.title()} selective borrowing",
               ylabel="Mean units per source", xlim=(-.5, 3.5))
        ax.margins(y=.32)
        ax.set_xticks(groups, ["S4 Comp.", "S4 Conf.", "S5 Comp.", "S5 Conf."])

    methods = [Patch(label=STYLES[m].label, **fill(m)) for m in SWEEP_METHODS]
    lines = [Line2D([], [], label=label, **reference) for label in
             ("NB (a)", "Target 0.05 (b)")]
    for handles, y in [(methods, .061), (lines, .014)]:
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, y),
                   ncol=len(handles), fontsize=9, columnspacing=1.25,
                   handlelength=1.6, handletextpad=.5, borderaxespad=0)
    _save_figure(fig, "fig_rpsuip_advantages", docs, previews)


def _app_value(summary, outcome, method, conflict_sources, column):
    rows = summary[
        (summary.outcome == outcome) & (summary.method == method)
        & (summary.conflict_sources == conflict_sources)
    ]
    if len(rows) != 1:
        raise ValueError(f"Expected one ACTG row for {outcome}/{method}/{conflict_sources}")
    return float(rows.iloc[0][column])


def _source_summary(raw, outcome):
    rows = raw[(raw.outcome == outcome) & (raw.method == "rps_uip") & (raw.conflict_sources == 1)]
    if rows.empty:
        raise ValueError(f"ACTG raw results are missing {outcome}/rps_uip/1-conflict rows")
    units = rows[["conflict_units", "compat_units"]].to_numpy(float)
    low, median, high = np.quantile(units, [.25, .5, .75], axis=0)
    return median, median - low, high - median


def figure_application(summary: pd.DataFrame, raw: pd.DataFrame, docs: Path, previews: Path | None = None) -> None:
    _require_columns(summary, {"outcome", "method", "conflict_sources", "mae", "D"}, "application summary")
    _require_columns(raw, {"outcome", "method", "conflict_sources", "conflict_units", "compat_units"}, "application raw")
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.8))
    fig.subplots_adjust(left=0.109, right=0.985, top=0.925, bottom=0.17, hspace=0.40, wspace=0.33)
    colors = ["#587A9A", "#C66B4E"]
    hatches = ["", "//"]
    x = np.arange(len(APP_METHODS))
    width = 0.43
    labels = [METHODS[key] for key in APP_METHODS]
    for panel, outcome in enumerate(OUTCOMES):
        ax = axes[0, panel]
        reference = _app_value(summary, outcome, "no_borrowing", 1, "mae")
        values_all = []
        for index, count in enumerate((1, 2)):
            values = [_app_value(summary, outcome, method, count, "mae") for method in APP_METHODS]
            values_all.extend(values)
            ax.bar(
                x + (index - 0.5) * width, values, width - 0.035, color=colors[index],
                hatch=hatches[index], edgecolor="#26343D", linewidth=0.45,
            )
            for pos, value in zip(x + (index - .5) * width, values):
                ax.annotate(f"{value:.3f}", (pos, max(value, reference)), xytext=(0, 3),
                            textcoords="offset points", ha="center", va="bottom", rotation=90)
        ax.set_ylim(0, max(reference, *values_all) * 1.85)
        ax.axhline(reference, color="#252525", linestyle="--", linewidth=1, zorder=4)
        # Keep the key above the tallest bar even when the baseline crosses bars.
        ax.plot([0.30, 0.39], [0.91, 0.91], transform=ax.transAxes,
                color="#252525", linestyle="--", linewidth=1)
        ax.text(0.41, 0.91, f"NB: {reference:.3f}", transform=ax.transAxes,
                ha="left", va="center", fontsize=9.0,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
        ax.set_title(("(a) Continuous CD4 deviation", "(b) Binary (CD4 > 350) deviation")[panel])
        ax.set_ylabel("Mean absolute deviation")
        ax.set_xticks(x, labels)
    ax = axes[1, 0]
    outcome_hatches = ["..", "\\\\"]
    outcome_colors = ["#2F4F4F", "#B5C2CC"]
    for index, outcome in enumerate(OUTCOMES):
        values = [_app_value(summary, outcome, method, 2, "D") for method in APP_METHODS]
        bars = ax.bar(
            x + (index - 0.5) * width, values, width - 0.035, color=outcome_colors[index],
            hatch=outcome_hatches[index], edgecolor="#26343D", linewidth=0.45,
        )
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9.0, rotation=90,
                     bbox=dict(facecolor="white", edgecolor="none", pad=0.2))
    ax.margins(y=0.34)
    ax.set_title("(c) Paired estimate shift")
    ax.set_ylabel("Mean absolute shift")
    ax.set_xticks(x, labels)
    ax = axes[1, 1]
    positions = np.arange(2)
    source_colors = ["#B87583", "#7291A6"]
    source_hatches = ["xx", "--"]
    source_labels = ["Conflicting naive", "Compatible ZDV"]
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
    ax.set_title("(d) Borrowed units (1-conflict pool)")
    ax.set_ylabel("Borrowed units (median and IQR)")
    ax.set_xticks(positions, ["Continuous", "Binary"])
    for center, height, palette, patterns, names in [
        (0.22, 0.064, colors, hatches, ["1-conflict", "2-conflict"]),
        (0.69, 0.064, outcome_colors, outcome_hatches, ["Continuous (SD)", "Binary (log-odds)"]),
        (0.5, 0.009, source_colors, source_hatches, source_labels),
    ]:
        handles = [
            Patch(facecolor=color, edgecolor="#26343D", hatch=hatch, label=name)
            for color, hatch, name in zip(palette, patterns, names)
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(center, height),
                   ncol=2, columnspacing=1, handletextpad=0.45, borderaxespad=0, fontsize=9.0)
    _save_figure(fig, "fig_application", docs, previews)


# Manuscript tables
SENS_SCENARIOS = ("I", "R2", "S1", "S3")

METHODS = {key: style.label for key, style in STYLES.items()}
PRIMARY = (
    "no_borrowing",
    "standard_uip",
    "ps_power_prior",
    "ps_sam",
    "rps_uip",
)
CALIBRATED = ("no_borrowing", "ps_power_prior", "ps_sam", "rps_uip")
SECOND_CELL = PRIMARY
COMPONENT = ("pooling", "no_ps", "rps_uip_ebal", "rps_uip_nopart", "rps_uip")
SETTINGS = (
    ("no_borrowing", "NB"),
    ("lam0.5", r"$\lambda=0.5$"),
    ("default", r"Default ($\lambda=1$)"),
    ("lam2.0", r"$\lambda=2$"),
    ("neutral", r"Neutral ($w=0.5$)"),
    ("hist_uip", r"Historical $U$"),
    ("model", "Model variance"),
)

TABLE_NAMES = (
    "tab_oc_continuous.tex",
    "tab_oc_binary.tex",
    "si_tab_component.tex",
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


def _fragment(columns: str, body: Sequence[str], size: str = "footnotesize") -> str:
    sep = "2.8pt" if size == "footnotesize" else "3.2pt"
    return "\n".join(
        (
            rf"\begingroup\{size}\setlength{{\tabcolsep}}{{{sep}}}%",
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
                r"$\mathrm{Bias}_0$",
                r"$\mathrm{RMSE}_0$",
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
                r"$\to0$",
                r"$\downarrow$",
                "",
            )
        ),
        r"\midrule",
    ]
    metrics = {method: [] for method in PRIMARY}
    for scenario in SCENARIOS:
        used = False
        for method in PRIMARY:
            pair = _pairs(frame, outcome, scenario, method)
            if pair is None:
                raise ValueError(f"Missing pair for {outcome}/{scenario}/{method}")
            null, alt = pair
            metrics[method].append((null["decision"], alt["decision"], null["coverage"],
                                    abs(null["bias"]), null["rmse"]))
            body.append(
                _row(
                    (
                        scenario if not used else "",
                        METHODS[method],
                        _rate_mcse(null),
                        _num(alt["decision"]),
                        _num(null["coverage"]),
                        _num(null["bias"]),
                        _num(null["rmse"]),
                        _num(null["mean_M"], 1),
                    )
                )
            )
            used = True
        if used and scenario != SCENARIOS[-1]:
            body.append(r"\addlinespace")
    body.append(r"\midrule")
    for i, method in enumerate(PRIMARY):
        type_i, rejection, coverage, bias, rmse = zip(*metrics[method])
        body.append(_row((
            "Worst-case" if i == 0 else "", METHODS[method],
            _num(max(type_i)), _num(min(rejection)), _num(min(coverage)),
            _num(max(bias)), _num(max(rmse)), "--",
        )))
    return _fragment("ll" + "r" * 6, body, "small")


def _paired_table(frame, scenarios, methods, *, mcse=False, binary_alt=False, settings=False):
    metrics = ("Type I (MCSE)" if mcse else "Type I", "Alt. rej.", r"$\mathrm{Cov}_0$")
    rmse = r"$\mathrm{RMSE}_0$"
    extra = (r"$\mathrm{Cov}_+$",) if binary_alt else ()
    n = 10 + len(extra)
    body = [
        _row(("", "", r"\multicolumn{4}{c}{Continuous}", rf"\multicolumn{{{n-6}}}{{c}}{{Binary}}")),
        rf"\cmidrule(lr){{3-6}}\cmidrule(lr){{7-{n}}}",
        _row(("Scen.", "Setting" if settings else "Method", *metrics, rmse, *metrics, *extra, rmse)),
        r"\midrule",
    ]
    for scenario in scenarios:
        if scenario != scenarios[0]:
            body.append(r"\addlinespace")
        for index, (key, label) in enumerate(methods):
            values = [scenario if index == 0 else "", label]
            for outcome in OUTCOMES:
                pair = _pairs(frame, outcome, scenario, key)
                if pair is None:
                    raise ValueError(f"Missing pair for {outcome}/{scenario}/{key}")
                null, alt = pair
                values.extend((_rate_mcse(null) if mcse else _num(null.decision),
                               _num(alt.decision), _num(null.coverage)))
                if binary_alt and outcome == "binary":
                    values.append(_num(alt.coverage))
                # Preserve the fourth decimal in the continuous frontier comparison.
                values.append(_num(null.rmse, 4 if mcse and outcome == "continuous" else 3))
            body.append(_row(values))
    return _fragment("ll" + "r" * (n - 2), body)


def _component_table(frame: pd.DataFrame) -> str:
    return _paired_table(frame, [s for s in SCENARIOS if s != "S5"],
                         [(m, METHODS[m]) for m in COMPONENT], mcse=True)


def _second_cell_table(frame: pd.DataFrame) -> str:
    return _paired_table(frame, ("I", "R2", "S3", "S4"),
                         [(m, METHODS[m]) for m in SECOND_CELL], binary_alt=True)


def _sensitivity_table(frame: pd.DataFrame) -> str:
    if "setting" in frame:
        frame = frame.drop(columns="method", errors="ignore").rename(columns={"setting": "method"})
    return _paired_table(frame, SENS_SCENARIOS, SETTINGS, settings=True)


def _heading(n: int, title: str) -> str:
    return rf"\multicolumn{{{n}}}{{@{{}}l}}{{\textit{{{title}}}}} \\"


def _cutoff(value: float, retained_draws=None) -> str:
    # Older CSVs omit draw counts. Only infer a grid in that case.
    grids = (2000, 600) if retained_draws is None else (retained_draws,)
    for denom in grids:
        if denom > 0 and int(denom) == denom and 0 <= value <= 1:
            denom = int(denom)
            count = round(value * denom)
            if abs(count / denom - value) < 1e-6:
                return f"{count}/{denom} ({value:.4f})"
    raise ValueError(f"Cutoff {value} is off the retained-draw grid {grids}")


def _calibrated_table(frame: pd.DataFrame) -> str:
    scenario_col = _col(frame, "scenario", "test_scenario")
    method_col = _col(frame, "method", "estimator")
    rule_col = _col(frame, "calibration", "calibration_rule", "threshold_rule", "null_set")
    denom_col = _col(frame, "cutoff_retained_draws", "retained_draws")
    threshold_col = _col(frame, "c_alpha", "threshold", "calibrated_threshold")
    legacy_grid = None
    if threshold_col and not denom_col:
        values = frame[threshold_col].to_numpy(float)
        if np.any(abs(np.round(values * 2000) / 2000 - values) >= 1e-6):
            legacy_grid = 600
    rejection_col = _col(frame, "rejection", "rejection_rate", "decision", "test_rejection")
    cal_i = _col(frame, "calibration_I_rejection", "calibration_i_rejection")
    drift = _col(frame, "calibration_drift_rejection")
    if not all((scenario_col, method_col, rule_col, threshold_col, rejection_col, cal_i, drift)):
        return _pending("psuipc_calibrated_oc.csv (unrecognized schema)")
    body = [
        _row(("Rule", "Method", r"$c_\alpha$", "Cal. I", "Cal. drift",
              "I T1", "I power", "S1 power", "S3 T1")),
        r"\midrule",
    ]
    for outcome in OUTCOMES:
        body.append(_heading(9, outcome.title()))
        for rule, label in (("agreement_I", "Agreement"), ("worst_case", "Worst case")):
            part = frame[(frame.outcome == outcome) & (frame[rule_col] == rule)]
            for index, method in enumerate(CALIBRATED):
                rows = part[part[method_col] == method]
                if any(rows[col].nunique() != 1 for col in (threshold_col, cal_i, drift)):
                    raise ValueError(f"Inconsistent calibration for {outcome}/{rule}/{method}")
                item = rows.iloc[0]
                rates = []
                for scenario, alt in (("I", False), ("I", True), ("S1", True), ("S3", False)):
                    mask = rows.theta_true > 0 if alt else rows.theta_true.abs() < 1e-10
                    rates.append(_num(rows.loc[mask & (rows[scenario_col] == scenario), rejection_col].item()))
                body.append(_row((label if index == 0 else "", METHODS[method],
                                  _cutoff(item[threshold_col], item[denom_col] if denom_col else legacy_grid), _num(item[cal_i]), _num(item[drift]), *rates)))
            if rule == "agreement_I" or outcome != OUTCOMES[-1]:
                body.append(r"\addlinespace")
    return _fragment("llrrrrrrr", body)


def _mcmc_table(audit: pd.DataFrame, primary: pd.DataFrame) -> str:
    fits = audit[audit.record_type == "audit_fit"]
    counts = fits.retained_draws
    length = str(int(counts.min()))
    if counts.max() != counts.min():
        length += f" to {int(counts.max())}"
    body = [
        _heading(7, f"Four-chain long-run audit, {length} retained draws per fit"),
        _row(("Group", "Fits", r"Max $\hat R$", "Min bulk ESS", "Min tail ESS",
              r"Max $|\Delta\hat\theta|$", "Decision agr.")),
        r"\midrule",
    ]
    diff = _col(fits, "abs_theta_mean_difference", "theta_mean_difference")
    for outcome in OUTCOMES:
        for selection in ("prespecified", "boundary"):
            group = fits[(fits.outcome == outcome) & (fits.selection == selection)]
            if group.empty:
                continue
            label = f"{outcome.title()}, {selection}"
            body.append(_audit_row(label, group, diff))
    body.append(_audit_row("All audited fits", fits, diff))
    audit_block = _fragment("lrrrrrr", body, "small")
    prod = primary.loc[primary.method == "rps_uip"]
    keys = ["outcome", "scenario", "theta_true", "idx"]
    metrics = ["rhat", "ess_bulk", "n_excluded_fit", "fallback_no_borrow"]
    if prod.empty or prod.duplicated(keys).any() or prod[metrics].isna().any().any():
        raise ValueError("Missing or duplicate primary rPS-UIP diagnostics")
    body = [
        _heading(7, "Two-chain primary production diagnostics for rPS-UIP"),
        _row(("Endpoint", "Primary fits", r"$\hat R>1.01$", r"Max $\hat R$",
              "Min bulk ESS", "Unique exclusions", "Whole-fit fallbacks")),
        r"\midrule",
    ]
    for outcome in (*OUTCOMES, "Combined"):
        group = prod if outcome == "Combined" else prod[prod.outcome == outcome]
        if set(group.scenario) != set(SCENARIOS):
            raise ValueError(f"Incomplete production diagnostics for {outcome}")
        body.append(_row((outcome.title(), f"{len(group):,}", f"{(group.rhat > 1.01).sum():,}",
                          _num(group.rhat.max(), 4), _num(group.ess_bulk.min(), 1),
                          int(group.n_excluded_fit.sum()), int(group.fallback_no_borrow.sum()))))
    return audit_block + r"\par\medskip" + _fragment("lrrrrrr", body, "small")


def _audit_row(label, group, diff):
    if group.empty:
        raise ValueError(f"Missing audit fits for {label}")
    return _row((label, len(group), _num(group.rhat.max(), 4), _num(group.ess_bulk.min(), 1),
                 _num(group.ess_tail.min(), 1), _num(group[diff].abs().max(), 4),
                 f"{int(group.decision_agreement.sum())}/{len(group)}"))


def _actg_table(summary: pd.DataFrame, representative: pd.DataFrame | None, raw: pd.DataFrame) -> str:
    def interval(row, key):
        med, lo, hi = (_num(row[f"{key}_{suffix}"], 1) for suffix in ("median", "q1", "q3"))
        return f"{med} ({lo}, {hi})"

    endpoints = {"continuous": "Continuous (SD)", "binary": "Binary (log-odds)"}
    keys = ["outcome", "method", "conflict_sources"]
    data = summary.set_index(keys, verify_integrity=True)
    counts = raw.groupby(keys)["split"].nunique().reindex(data.index)
    if not data.splits.eq(counts).all() or data.splits.nunique() != 1:
        raise ValueError("ACTG split counts disagree across raw and summary data")
    body = [
        _heading(7, f"Summary across {int(summary.splits.iloc[0])} partitions"),
        _row(("", r"\multicolumn{2}{c}{MAE}", "", r"\multicolumn{3}{c}{Median (IQR)}")),
        r"\cmidrule(lr){2-3}\cmidrule(lr){5-7}",
        _row(("Method", "1-conf.", "2-conf.", r"Paired $\Delta_{\mathrm{pool}}$", "1-conf. units", "2-conf. units", r"1-conf. total $\bar M$")),
        r"\midrule",
    ]
    for outcome, title in endpoints.items():
        medians, _, _ = _source_summary(raw, outcome)
        body.append(_heading(7, f"{title}, median compatible ZDV units for rPS-UIP in 1-conflict pools: {medians[1]:.1f}"))
        for method in (*PRIMARY[:-1], "no_ps", "rps_uip"):
            one, two = (data.loc[(outcome, method, k)] for k in (1, 2))
            if not np.isclose(one.D, two.D):
                raise ValueError(f"Inconsistent paired ACTG175 summary for {outcome}/{method}")
            body.append(_row((METHODS[method], _num(one.mae), _num(two.mae), _num(one.D),
                              interval(one, "conflict"), interval(two, "conflict"), interval(one, "M"))))
        if outcome == "continuous":
            body.append(r"\addlinespace")
    summary_block = _fragment("lrrrrrr", body, "small")
    if representative is None:
        return _pending("psuipc_application_rep.csv")
    rep = representative[(representative.method == "rps_uip") & (representative.conflict_sources == 1)]
    sources = rep.set_index(["outcome", "source"], verify_integrity=True)
    columns = ("m_k", "inc_prob", "units")
    body = [
        _heading(4, "Representative rPS-UIP partition"),
        _row(("Source", "$m_k$", r"$\Pr(k \in \mathcal{S} \mid \mathcal{D},\mathcal{H},\mathbf{X})$", r"$\bar M_k$")),
        r"\midrule",
    ]
    for outcome, title in endpoints.items():
        body.append(_heading(4, title))
        for source in ("ZDV-exp A", "ZDV-exp B", "Naive alt."):
            row = sources.loc[(outcome, source)]
            values = [_num(row[c], 4 if 0 < row[c] < 0.001 else 3) for c in columns]
            body.append(_row((source, *values)))
        if outcome == "continuous":
            body.append(r"\addlinespace")
    return summary_block + r"\par\medskip" + _fragment("lrrr", body, "small")


def verify_elsarticle(paths: Sequence[Path]) -> None:
    """Compile every fragment under elsarticle and reject horizontal overflow."""

    engine = shutil.which("pdflatex")
    if engine is None:
        raise RuntimeError("pdflatex is required for elsarticle table verification")
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="psuipc-tables-") as temp_name:
        temp = Path(temp_name)
        for index, path in enumerate(paths):
            fragment = path.read_text(encoding="utf-8")
            expected = "small" if path.name.startswith(("tab_oc_", "si_tab_mcmc", "si_tab_actg")) else "footnotesize"
            sizes = re.findall(r"\\begingroup\\(\w+)", fragment)
            if not sizes or set(sizes) != {expected} or re.search(r"\\(tiny|scriptsize)\b", fragment):
                raise ValueError(f"Expected {expected} in {path}")
            source = "\n".join(
                (
                    r"\documentclass[final,3p,times,number,sort&compress]{elsarticle}",
                    r"\usepackage{booktabs,amsmath,array}",
                    r"\begin{document}",
                    r"\begin{table*}[p]\centering",
                    fragment,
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
            if not re.search(r"\(1 page,", log):
                problems.append("expected a single page")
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
        generated.append(_write(tables, "si_tab_component.tex", _pending("psuipc_summary.csv")))
    else:
        for outcome in OUTCOMES:
            generated.append(_write(tables, f"tab_oc_{outcome}.tex", _primary_table(primary, outcome)))
        generated.append(_write(tables, "si_tab_component.tex", _component_table(primary)))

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
            _actg_table(application, representative, _read_csv(app_dir, "application_raw"))
            if application is not None else _pending("psuipc_application_summary.csv"),
        )
    )
    for path in generated:
        if "Production output unavailable" in path.read_text(encoding="utf-8"):
            raise ValueError(f"Missing data or schema mismatch for {path}")
    verify_elsarticle(generated)
    print(f"verify_elsarticle: {len(generated)} tables passed")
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
    figure_rpsuip_advantages(
        _read_csv(results, "summary_nc60rh5"), _read_csv(results, "calibrated_oc"),
        _read_csv(results, "primary_raw"), docs, previews,
    )
    figure_application(app_summary, app_raw, docs, previews)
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
