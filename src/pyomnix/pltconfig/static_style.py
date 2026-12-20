"""Shared non-TeX style values. Importing this module must not change rcParams."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.figure import Figure

PLOT_DPI = 300
FONT = "Times New Roman"
FONT_SIZE = 10.5
MATH_FONT = "stix"
LEGEND_FONT = {"family": FONT, "weight": "normal", "size": 8}
SPINE_WIDTH = 0.7
MAJOR_WIDTH = 0.7
MAJOR_LENGTH = 4
MINOR_WIDTH = 0.5
MINOR_LENGTH = 1.5


def style_figure_text(fig: Figure) -> None:
    """Apply the notebook fonts locally, including tick labels and colorbars."""
    from matplotlib.font_manager import font_scalings
    from matplotlib.text import Text

    for text in fig.findobj(Text):
        text.set_usetex(False)
        text.set_math_fontfamily(MATH_FONT)
        text.set_fontfamily(FONT)
        text.set_fontsize(FONT_SIZE)
    for ax in fig.axes:
        ax.title.set_fontsize(FONT_SIZE * font_scalings["large"])
        if (legend := ax.get_legend()) is not None:
            for label in legend.get_texts():
                label.set_fontsize(LEGEND_FONT["size"])
