"""Figure style for the paper: IEEE column widths, recessive chrome, validated series colors.

The first three categorical slots pass every colorblind and normal-vision check, all pairs, on
white; the second and third are below 3:1 contrast, so every figure that uses them carries a
legend or direct labels. Text never takes a series color.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

COLUMN_WIDTH = 3.5
"""Width of one IEEE column, inches."""
TEXT_WIDTH = 7.16
"""Width of both IEEE columns, inches."""

INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SERIES = (BLUE, ORANGE, AQUA)
"""Categorical slots in fixed order; never cycled past three in one figure."""

WASH_ALPHA = 0.10


def apply() -> None:
    """Set matplotlib defaults for paper figures."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "mathtext.fontset": "dejavusans",
            "text.color": INK,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "lines.linewidth": 1.4,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "lines.markersize": 4,
            "legend.frameon": False,
            "legend.handlelength": 1.6,
        }
    )


def reference_line(
    ax: Axes, *, y: float | None = None, x: float | None = None, **kwargs: Any
) -> None:
    """A dashed reference line in the secondary ink, never a series color."""
    style: dict[str, Any] = {
        "color": INK_SECONDARY,
        "linestyle": (0, (4, 3)),
        "linewidth": 1.0,
        "zorder": 1,
    }
    style.update(kwargs)
    if y is not None:
        ax.axhline(y, **style)
    if x is not None:
        ax.axvline(x, **style)


def label(ax: Axes, x: float, y: float, text: str, **kwargs: Any) -> None:
    """A direct label in the text ink."""
    style: dict[str, Any] = {"color": INK, "fontsize": 7, "va": "center"}
    style.update(kwargs)
    ax.text(x, y, text, **style)


def save(fig: Figure, root: Path, name: str) -> Path:
    """Write the paper's PDF to paper/figures and a PNG preview to runs/figures.

    The PDF carries no creation date, so rerunning a script reproduces it byte for byte.
    """
    pdf = root / "paper" / "figures" / f"{name}.pdf"
    png = root / "runs" / "figures" / f"{name}.png"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf, metadata={"CreationDate": None})
    fig.savefig(png)
    plt.close(fig)
    return pdf
