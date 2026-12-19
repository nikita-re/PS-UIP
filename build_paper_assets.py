"""Build two-column CCT figures and booktabs fragments from study summaries.

Architecture export additionally needs pdflatex with standalone and TikZ,
and PyMuPDF (fitz). Pillow is installed with Matplotlib.
"""

import argparse
import subprocess
import tempfile
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
import numpy as np
import pandas as pd


class Style(NamedTuple):
    name: str
    color: str
    ls: str
    marker: str
    hatch: str
    lw: float
    z: int = 4


STYLES = MappingProxyType(
    {
        "no_borrowing": Style("No borrowing", "#595959", ":", "o", "..", 1.5),
        "pooling": Style("Pooling", "#CC79A7", "-.", "v", "//", 1.5),
        "standard_uip": Style("Full-borrow UIP", "#0072B2", "--", "s", r"\\", 1.6),
        "ps_power_prior": Style("Matched PS-PP", "#E69F00", "-.", "^", "xx", 1.6),
        "ps_uip_c": Style("PS-UIP", "#009E73", "-", "D", "", 2.2, 10),
        "ps_uip_psonly": Style(
            r"PS-UIP ($\rho_k$ only)", "#56B4E9", "--", "P", "++", 1.6
        ),
        "ps_sam": Style("SAM-inspired mixture", "#D55E00", ":", "X", "--", 1.6),
    }
)
MAIN = list(STYLES)[:5]
APP = [MAIN[0], *MAIN[2:]]
COMP = list(STYLES)[4:]
SC = ["I", "R1", "R2", "S1", "S2", "S3"]
OUT = ["continuous", "binary"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "cm",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.linestyle": "--",
        "grid.alpha": 0.25,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "hatch.linewidth": 0.6,
    }
)


def preview(path, bw):
    if bw:
        with Image.open(path) as im:
            im.convert("L").save(bw / path.name, dpi=(300, 300))


def export(fig, name, args):
    for ext in ("pdf", "png"):
        path = args.figures / f"fig_{name}.{ext}"
        fig.savefig(path, dpi=300, facecolor="white")
    preview(path, args.bw_preview_dir)
    plt.close(fig)


def legend(fig, keys, lines=False):
    handles = [
        Line2D(
            [],
            [],
            color=s.color,
            marker=s.marker,
            ms=5,
            ls=s.ls if lines else "none",
            lw=s.lw,
            label=s.name,
        )
        for s in map(STYLES.get, keys)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(keys),
        columnspacing=1.25,
        handletextpad=0.5,
        handlelength=2.8 if lines else 1,
    )


def target(ax):
    ax.axhline(0.05, color="#343434", ls="--", lw=0.9)
    ax.text(0.98, 0.96, "Target: 0.05", transform=ax.transAxes, ha="right", va="top")


def oc(data, args):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5))
    fig.subplots_adjust(
        left=0.095, right=0.985, bottom=0.144, top=0.925, hspace=0.42, wspace=0.24
    )
    for i, o in enumerate(OUT):
        for j, ax in enumerate(axes[i]):
            part = data[(data.outcome == o) & ((data.theta_true > 0) == bool(j))]
            for k in range(0, 6, 2):
                ax.axvspan(k - 0.5, k + 0.5, color="#f2f4f5", zorder=0)
            for k, m in enumerate(MAIN):
                s = STYLES[m]
                g = part[part.method == m].set_index("scenario").loc[SC]
                ax.errorbar(
                    np.arange(6) + (k - 2) * 0.175,
                    g.decision,
                    yerr=1.96 * g.decision_mcse,
                    fmt=s.marker,
                    ms=4.3,
                    elinewidth=1,
                    capsize=1.25,
                    color=s.color,
                    zorder=s.z,
                )
            ax.set_xticks(range(6), SC)
            ax.set_xlim(-0.5, 5.5)
            ax.set_ylabel("Rejection rate")
            title = r"Power ↑ Higher is better" if j else r"Type I error ($\theta=0$)"
            ax.set_title(o.title() + " · " + title)
            if not j:
                ax.set_ylim(
                    -0.035, (part.decision + 1.96 * part.decision_mcse).max() * 1.23
                )
                target(ax)
            else:
                ax.set_ylim(-0.035, 1.05)
    legend(fig, MAIN)
    export(fig, "oc_tradeoff", args)


def sweep(data, args):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.7))
    fig.subplots_adjust(
        left=0.091, right=0.98, bottom=0.19, top=0.92, hspace=0.49, wspace=0.34
    )
    for i, o in enumerate(OUT):
        for j, ax in enumerate(axes[i]):
            part = data[(data.outcome == o) & ((data.theta_true > 0) == (j == 2))]
            for m in MAIN[2:]:
                s = STYLES[m]
                g = part[part.method == m].sort_values("delta")
                x = g.delta.to_numpy()
                y = (g.rmse if j == 1 else g.decision).to_numpy()
                if j != 1:
                    e = 1.96 * np.sqrt(y * (1 - y) / g.R.to_numpy())
                    ax.fill_between(x, y - e, y + e, color=s.color, alpha=0.12, lw=0)
                ax.plot(
                    x,
                    y,
                    color=s.color,
                    ls=s.ls,
                    marker=s.marker,
                    lw=s.lw,
                    ms=4.3,
                    zorder=s.z,
                    markeredgewidth=0.45,
                    markeredgecolor="white",
                )
            ax.set_title(
                [
                    "Type I error",
                    r"$\mathrm{RMSE}_0$ ↓ Lower is better",
                    "Power ↑ Higher is better",
                ][j]
            )
            ax.set_xticks([-0.8, -0.4, 0, 0.4, 0.8])
            if i:
                ax.set_xlabel(r"Control drift $\delta$")
            if j == 0:
                ax.set_ylabel(o.title())
                ax.set_ylim(-0.035, (ax.get_ylim()[1]) * 1.19)
                target(ax)
            if j == 2:
                ax.set_ylim(-0.03, 1.045)
    legend(fig, MAIN[2:], True)
    export(fig, "sweep", args)


def borrowing(data, args):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    fig.subplots_adjust(left=0.095, right=0.99, bottom=0.21, top=0.89, wspace=0.25)
    for o, ax in zip(OUT, axes):
        ax.set_title(o.title())
        ax.set_ylabel(r"Mean borrowed units $\bar M$")
        ax.set_ylim(0, 365)
        ax.axhline(300, ls="--", color="#343434", lw=1)
        ax.text(
            0.98,
            0.98,
            "Higher in I, lower in S1–S3",
            ha="right",
            va="top",
            transform=ax.transAxes,
            color="#454545",
        )
        ax.text(
            0.02, 0.79, "Full-borrow UIP cap (300)", va="top", transform=ax.transAxes
        )
        for k, m in enumerate(COMP[1::-1]):
            s = STYLES[m]
            g = (
                data[(data.outcome == o) & (data.method == m) & (data.theta_true == 0)]
                .set_index("scenario")
                .loc[SC]
            )
            bars = ax.bar(
                np.arange(6) + (k - 0.5) * 0.4,
                g.mean_M,
                0.38,
                color=s.color,
                hatch=s.hatch,
                label=s.name,
                zorder=s.z,
                edgecolor="#26343d",
                linewidth=0.45,
            )
            ax.bar_label(
                bars,
                labels=[f"{v:.1f}" if v >= 1 else f"{v:.2g}" for v in g.mean_M],
                rotation=90,
                padding=3,
                zorder=11,
            )
        ax.set_xticks(range(6), SC)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2)
    export(fig, "borrowing_mechanism", args)


def application(data, rep, args):
    fig, axes = plt.subplots(
        1, 3, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.12, 1.12, 1]}
    )
    fig.subplots_adjust(left=0.074, right=0.986, bottom=0.37, top=0.78, wspace=0.33)
    for i, metric in enumerate(["error", "width"]):
        ax = axes[i]
        for k, (col, hatch) in enumerate([("#4A6FA5", ""), ("#D9822B", "//")]):
            g = data[data.ddi_sources == k + 1].set_index("method").loc[APP]
            ax.bar(
                np.arange(4) + (k - 0.5) * 0.39,
                g[metric + "_mean"],
                0.37,
                yerr=g[metric + "_sd"],
                capsize=2,
                color=col,
                hatch=hatch,
                edgecolor="#273543",
                linewidth=0.4,
                label=f"{k + 1} ddI source" + ("s" if k else ""),
                error_kw={"elinewidth": 0.85},
            )
        ax.set_title(
            [r"(a) Mean $|\hat\theta-\theta^\star|$", "(b) 95% EB interval width"][i],
            pad=22,
        )
        ax.text(
            0.5,
            1.04,
            ["↓ Lower is better", "Narrower = higher precision"][i],
            transform=ax.transAxes,
            ha="center",
        )
        ax.set_xticks(
            range(4),
            ["No\nborrowing", "Full-borrow\nUIP", "Matched\nPS-PP", "PS-UIP"],
            rotation=46,
            ha="right",
            rotation_mode="anchor",
        )
        ax.set_ylim(bottom=0)
    ax = axes[2]
    ax.set_title("(c) Borrowed units", pad=22)
    ax.text(
        0.5,
        1.04,
        r"$m_k r_k \rho_k^\star$  ·  Seed " + str(rep.seed.iloc[0]),
        transform=ax.transAxes,
        ha="center",
    )
    bars = ax.bar(
        range(3),
        rep.units,
        0.68,
        color=["#3B5978", "#7A95B0", "#B8C4CE"],
        edgecolor="#273543",
        linewidth=0.4,
    )
    ax.bar_label(
        bars,
        labels=[f"{u:.1f}" if u >= 1 else f"{u:.2f}" for u in rep.units],
        padding=3,
    )
    ax.set_ylim(0, rep.units.max() * 1.21)
    labels = [
        row.source
        + "\n"
        + r"($\rho^\star"
        + ("<0.001" if row.rho < 0.001 else f"={row.rho:.2f}")
        + "$)"
        for row in rep.itertuples()
    ]
    ax.set_xticks(range(3), labels, rotation=46, ha="right", rotation_mode="anchor")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.354, -0.014),
        ncol=2,
    )
    export(fig, "application", args)


TYPE = r"Type I $\to 0.05$"
POWER = r"Power $\uparrow^\ast$"
RMSE = r"$\mathrm{RMSE}_0\downarrow$"


def row(values):
    return " & ".join(values) + r" \\"


def table(args, name, cols, body):
    text = [
        r"\begingroup\footnotesize\setlength{\tabcolsep}{1pt}%",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + cols + r"@{}}",
        r"\toprule",
        *body,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\endgroup",
    ]
    (args.tables / f"tab_{name}.tex").write_text(
        "\n".join(text) + "\n", encoding="utf8"
    )


def pair(df, o, s, m):
    g = df[(df.outcome == o) & (df.scenario == s) & (df.method == m)].sort_values(
        "theta_true"
    )
    if len(g) != 2 or g.theta_true.iloc[0] != 0 or g.theta_true.iloc[1] <= 0:
        raise ValueError(f"Expected one null and one alternative for {o}, {s}, {m}")
    return g.iloc[0], g.iloc[1]


def tables(main, abl, second, sens, args):
    for o in OUT:
        body = [
            row(
                [
                    "Scenario",
                    "Method",
                    "Type I (MCSE)",
                    "Power",
                    r"$\mathrm{Cov}_0$",
                    r"$\mathrm{Cov}_+$",
                    r"$\mathrm{Bias}_0$",
                    r"$\mathrm{RMSE}_0$",
                    r"$\mathrm{RMSE}_+$",
                    r"$\bar M$",
                ]
            ),
            row(
                [
                    "",
                    "",
                    r"$\to 0.05$",
                    r"$\uparrow^\ast$",
                    r"$\to 0.95$",
                    r"$\to 0.95$",
                    r"$\to 0$",
                    r"$\downarrow$",
                    r"$\downarrow$",
                    "",
                ]
            ),
            r"\midrule",
        ]
        for s in SC:
            if s != "I":
                body.append(r"\addlinespace")
            for m in MAIN:
                a, b = pair(main, o, s, m)
                body.append(
                    row(
                        [
                            s if m == MAIN[0] else "",
                            STYLES[m].name,
                            f"{a.decision:.3f} ({a.decision_mcse:.3f})",
                            *[
                                f"{x:.3f}".replace("-0.000", "0.000")
                                for x in (
                                    b.decision,
                                    a.coverage,
                                    b.coverage,
                                    a.bias,
                                    a.rmse,
                                    b.rmse,
                                )
                            ],
                            f"{a.mean_M:.1f}",
                        ]
                    )
                )
        table(args, "oc_" + o, "ll" + "r" * 8, body)
    for name, data, keys, cols in [
        ("component", abl, COMP, 3),
        ("secondcell", second, APP, 2),
    ]:
        header = [TYPE, POWER, RMSE][:cols]
        body = [
            row(
                ["", ""] + [rf"\multicolumn{{{cols}}}{{c}}{{{o.title()}}}" for o in OUT]
            ),
            rf"\cmidrule(lr){{3-{2 + cols}}}\cmidrule(lr){{{3 + cols}-{2 + 2 * cols}}}",
            row(["Scenario", "Method"] + header * 2),
            r"\midrule",
        ]
        for s in SC:
            if s != "I":
                body.append(r"\addlinespace")
            for m in keys:
                vals = []
                for o in OUT:
                    a, b = pair(data, o, s, m)
                    vals.extend([a.decision, b.decision, a.rmse][:cols])
                body.append(
                    row(
                        [s if m == keys[0] else "", STYLES[m].name]
                        + [f"{v:.3f}" for v in vals]
                    )
                )
        table(args, name, "ll" + "r" * (cols * 2), body)
    body = [row(["Setting"] + SC)]
    settings = {
        "no_borrowing": "No borrowing",
        "c0.5": "Exponential, $c=0.5$",
        "default": "Exponential, $c=1$",
        "c2.0": "Exponential, $c=2$",
        "invT": "Reciprocal, $1/T$",
    }
    for o in OUT:
        for j, title in enumerate([TYPE, POWER]):
            body.extend(
                [
                    r"\midrule",
                    rf"\multicolumn{{7}}{{l}}{{{o.title()}, {title}}} \\",
                    r"\addlinespace[2pt]",
                ]
            )
            for key, label in settings.items():
                g = (
                    sens[
                        (sens.outcome == o)
                        & (sens.setting == key)
                        & ((sens.theta_true > 0) == bool(j))
                    ]
                    .set_index("scenario")
                    .loc[SC]
                )
                body.append(row([label] + [f"{v:.3f}" for v in g.decision]))
    table(args, "sensitivity", "lrrrrrr", body)


ARCHITECTURE = r"""\documentclass[tikz,border=3pt]{standalone}
\usepackage{amsmath}
\usetikzlibrary{arrows.meta,calc}
\definecolor{ink}{HTML}{213D52}
\definecolor{pale}{HTML}{EDF3F6}
\begin{document}
\begin{tikzpicture}[x=1pt,y=1pt,font=\sffamily\fontsize{8.5}{11}\selectfont,
  flow/.style={-{Stealth[length=4pt]},draw=ink,line width=.9pt},
  title/.style={font=\sffamily\bfseries\fontsize{9}{11}\selectfont,text=ink,align=center},
  body/.style={align=center,inner sep=0pt}]
\foreach \x in {0,130,260,390}{
  \draw[rounded corners=3pt,fill=pale,draw=ink!60] (\x,0) rectangle ++(120,-179);
  \draw[ink!35] (\x,-33) -- ++(120,0);
}
\node[title] at (60,-17) {Inputs};
\node[title] at (190,-17) {Stage 1\\Covariate transport};
\node[title] at (320,-17) {Stage 2\\Control-only discount};
\node[title] at (450,-17) {UIP assembly and\\trial analysis};
\node[body] at (60,-64) {Current trial\\[3pt]$(Y_i,Z_i,\mathbf{x}_i^C)$\\[5pt]Controls ($Z_i=0$)\\enter both stages};
\node[body] at (60,-135) {$K$ historical\\control sources\\[4pt]$(Y_{ik}^H,\mathbf{x}_{ik}^H)$};
\node[body] at (190,-105) {Membership score\\$\hat e_k(\mathbf{x})$\\[6pt]Common support and\\winsorized weights $q_{ik}$\\[6pt]Kish size $m_k$ and\\overlap $r_k$\\[6pt]Centered working fit\\$(\hat\alpha_k,s_k)$};
\node[body] at (320,-105) {Current control fit\\$(\hat\alpha_C,s_C)$\\[6pt]Source conflict\\$T_k\to\rho_k$\\[6pt]Pooled conflict\\$T_g\to\rho_g$\\[6pt]Combined discount\\$\rho_k^\star=\min(\rho_k,\rho_g)$};
\node[body] at (450,-105) {Borrowed units\\$a_k=m_k r_k\rho_k^\star$\\$M=\sum_k a_k$\\[4pt]Unit shares $w_k\propto a_k$\\Precision $a_k/(m_k s_k^2)$\\[6pt]Calibrated prior on $\beta_0$\\$+$ current trial likelihood\\[6pt]Posterior inference on $\theta$};
\foreach \x in {120,250,380}{\draw[flow] (\x,-105) -- ++(10,0);}
\draw[flow] (60,0) -- (60,18) -- node[above=2pt,text=ink] {Treatment arm ($Z_i=1$) enters the final analysis only} (450,18) -- (450,0);
\end{tikzpicture}
\end{document}
"""


def architecture(args):
    import fitz

    path = args.figures / "fig_architecture.tex"
    path.write_text(ARCHITECTURE, encoding="utf8")
    with tempfile.TemporaryDirectory() as temp:
        result = subprocess.run(
            [
                "pdflatex",
                "-halt-on-error",
                "-interaction=nonstopmode",
                str(path.resolve()),
            ],
            check=False,
            cwd=temp,
            stdout=subprocess.PIPE,
        )
        if result.returncode or b"Overfull" in result.stdout:
            raise RuntimeError(result.stdout.decode(errors="replace")[-2000:])
        pdf = path.with_suffix(".pdf")
        pdf.write_bytes((Path(temp) / pdf.name).read_bytes())
    png = path.with_suffix(".png")
    with fitz.open(pdf) as doc:
        doc[0].get_pixmap(dpi=300).save(png)
    preview(png, args.bw_preview_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-dir", type=Path, default=Path("results"))
    parser.add_argument("--app-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("paper"))
    parser.add_argument("--bw-preview-dir", type=Path)
    args = parser.parse_args()
    args.figures = args.out_dir / "figures"
    args.tables = args.out_dir / "tables"
    for folder in (args.figures, args.tables, args.bw_preview_dir):
        if folder:
            folder.mkdir(parents=True, exist_ok=True)

    def read(name, folder=None):
        return pd.read_csv((folder or args.outputs_dir) / f"psuipc_{name}.csv")

    primary = read("summary")
    abl = read("summary_ablation")
    tables(primary, abl, read("summary_nc60rh5"), read("sensitivity"), args)
    oc(primary, args)
    sweep(read("sweep"), args)
    borrowing(abl, args)
    application(
        read("application_summary", args.app_dir),
        read("application_rep", args.app_dir),
        args,
    )
    architecture(args)


if __name__ == "__main__":
    main()
