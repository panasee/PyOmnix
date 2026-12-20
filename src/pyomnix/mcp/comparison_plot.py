"""Draw a PyOmnix comparison. Also shipped as standalone analysis.py with each result."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def draw_comparison(folder: Path, output: Path) -> None:
    """Run the actual replay script without touching the host's process-wide rcParams."""
    import subprocess
    import sys

    subprocess.run([sys.executable, "-P", str(folder / "analysis.py"), str(output)], check=True)


def _render(data: pd.DataFrame, metadata: dict, output: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    style = metadata["style"]
    fig = Figure(figsize=style["figsize_inches"], dpi=style["dpi"], layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    handles = []
    for index, frame in data.groupby("source", sort=False):
        series = metadata["series"][index]
        for segment, part in frame.groupby("segment", sort=False):
            line, = ax.plot(part["x"], part["y"], color=series["color"], **style["line"])
            if segment == 0:
                handles.append(line)
    ax.set(xlabel=metadata["xlabel"], ylabel=metadata["ylabel"])
    ax.legend(handles, [s["label"] for s in metadata["series"]],
              prop=style["legend"], edgecolor="black")
    for fmt in ("png", "pdf"):
        with (output / f"figure.{fmt}").open("xb") as handle:
            fig.savefig(handle, format=fmt, dpi=style["dpi"])


if __name__ == "__main__":
    import argparse
    import matplotlib as mpl

    parser = argparse.ArgumentParser(description="Replot the saved comparison in a new directory.")
    parser.add_argument("output_dir", type=Path)
    destination = parser.parse_args().output_dir
    folder = Path(__file__).resolve().parent
    config = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    table = folder / "processed_data.csv"
    if digest(table) != config["processed_sha256"]:
        raise ValueError("processed_data.csv has changed since export.")
    points = pd.read_csv(table, converters={"x": float, "y": float})
    mpl.rcdefaults()
    mpl.rcParams.update(config["style"]["rc"])
    destination.mkdir(parents=True, exist_ok=False)
    _render(points, config, destination)
