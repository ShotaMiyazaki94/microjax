"""Plot CPU accuracy and relative speed from a completed benchmark grid.

Accuracy uses all selected positions with valid references. Speed compares
matched timings where both solvers meet the error target. Intervals show
how the estimates vary under stratified resampling of lens configurations.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
import numpy as np

from cpu_benchmark_stats import estimate

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID, EMPTY = "#222222", "#777777", "#dddddd", "#eeeeee"
BLUE, ORANGE = "#31688e", "#b45f2a"
TARGET = 1e-3
MIN_CONFIGS = 15
BOOTSTRAPS = 4000
SEED = 20261106
ACCURACY_QUANTILE = 0.99


def style():
    """Apply common plot settings and retain editable text in SVG figures."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "normal",
            "axes.labelsize": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#888888",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
        }
    )


def load_data(directory):
    """Read a complete run and return accuracy points, timing pairs and metadata.

    Keep at most one matched timing per configuration. The speed ratio
    is ``t_VBM / t_microJAX``, so values above one favour microJAX.
    The returned metadata records exclusions for each comparison.
    """
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata["state"] != "complete":
        raise ValueError("Benchmark is incomplete; do not present a partial run as full coverage")
    with (directory / "cpu.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != metadata["profiles"]["ld"]["selected_points"]:
        raise ValueError("Incomplete LD accuracy rows")
    fields = ("q", "s", "rho", "reference", "magnification", "relative_error")
    points = {key: np.asarray([float(row[key]) for row in rows]) for key in fields}
    for key in ("config_id", "stratum_id"):
        points[key] = np.asarray([int(row[key]) for row in rows])
    if not np.all(np.isfinite(points["magnification"]) & (points["magnification"] > 0)):
        raise ValueError("Report nonfinite/nonpositive CPU estimates before plotting")
    reference_valid = np.isfinite(points["reference"]) & (points["reference"] > 0)
    points = {key: values[reference_valid] for key, values in points.items()}
    with (directory / "timing.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    records = []
    for row in rows:
        references = np.asarray(json.loads(row["reference_magnifications"]))
        cpu_values = np.asarray(json.loads(row["cpu_magnifications"]))
        if row["speed_eligible"] != "True" or not np.all(np.abs(cpu_values / references - 1) <= TARGET):
            continue
        record = {key: float(row[key]) for key in ("q", "s", "rho", "cpu_seconds_per_point", "vbm_seconds_per_point")}
        record.update({key: int(row[key]) for key in ("config_id", "stratum_id")})
        record["reference"] = float(references[0])
        record["ratio"] = record["vbm_seconds_per_point"] / record["cpu_seconds_per_point"]
        records.append(record)
    groups = {key: np.asarray([row[key] for row in records]) for key in records[0]}
    if len(np.unique(groups["config_id"])) != len(groups["config_id"]):
        raise ValueError("The bounded benchmark must have one measured source per configuration")
    metadata["plotted"] = {
        "accuracy_positions": len(points["q"]),
        "missing_references": int(np.sum(~reference_valid)),
        "matched_timings": len(records),
        "excluded_timings": len(rows) - len(records),
    }
    return points, groups, metadata


def stat(data, key, selected=None, *, quantile=0.5, log=False):
    """Estimate a quantile in selected rows while resampling the full input.

    Intervals require at least 15 configurations and, for relative error,
    at least 50 points. Log-space quantiles return to the original units.
    """
    if selected is None:
        selected = np.ones(len(data[key]), dtype=bool)
    return estimate(
        data[key][selected],
        data["config_id"][selected],
        data["stratum_id"][selected],
        quantile=quantile,
        log=log,
        min_configs=MIN_CONFIGS,
        min_points=50 if key == "relative_error" else 0,
        repeats=BOOTSTRAPS,
        seed=SEED,
        frame_config_ids=data["config_id"],
        frame_strata=data["stratum_id"],
    )


def in_bin(values, edges, index):
    """Select a left-closed bin, including the upper edge of the last bin."""
    return (values >= edges[index]) & (
        (values <= edges[index + 1]) if index == len(edges) - 2 else (values < edges[index + 1])
    )


def statistics(points, groups, metadata):
    """Tabulate median speed ratios and 99th-percentile errors in two-dimensional bins.

    Return bin edges and one record per region and metric, with original
    grid coverage alongside measured counts and resampling intervals.
    """
    edges = {key: np.asarray(metadata["sampling"][key + "_edges"]) for key in ("q", "rho")}
    edges["reference"] = np.asarray(metadata["sampling"]["magnification_edges"])
    combinations = (("q", "rho"), ("reference", "rho"), ("reference", "q"))
    cells = []
    for metric, data, key, quantile, log in (
        ("speed", groups, "ratio", 0.5, True),
        ("accuracy", points, "relative_error", ACCURACY_QUANTILE, False),
    ):
        for x, y in combinations:
            for iy in range(len(edges[y]) - 1):
                for ix in range(len(edges[x]) - 1):
                    selected = in_bin(data[x], edges[x], ix) & in_bin(data[y], edges[y], iy)
                    population = [
                        row
                        for row in metadata["sampling"]["coverage"]
                        if (
                            row["q_bin"] == ix and row["rho_bin"] == iy
                            if x == "q"
                            else row["mag_bin"] == ix and row[y + "_bin"] == iy
                        )
                    ]
                    frame_configs = (
                        next(
                            row["population_configs"]
                            for row in metadata["sampling"]["strata"]
                            if row["stratum_id"] == iy * 5 + ix
                        )
                        if x == "q"
                        else sum(row["configurations"] for row in population)
                    )
                    cells.append(
                        {
                            "metric": metric,
                            "quantile": quantile,
                            "x": x,
                            "y": y,
                            "ix": ix,
                            "iy": iy,
                            "x_low": float(edges[x][ix]),
                            "x_high": float(edges[x][ix + 1]),
                            "y_low": float(edges[y][iy]),
                            "y_high": float(edges[y][iy + 1]),
                            "n_frame_configurations": frame_configs,
                            "n_frame_positions": sum(row["source_points"] for row in population),
                            **stat(data, key, selected, quantile=quantile, log=log),
                        }
                    )
    return edges, cells


def ratio_label(value, _=None):
    """Format a speed tick as a multiple or a reciprocal below unity."""
    return f"1/{round(1 / value):d}×" if value < 1 else f"{value:g}×"


def log_axis(ax, axis):
    """Show major grid lines and labels on the requested logarithmic axis."""
    getattr(ax, f"set_{axis}scale")("log")
    getattr(ax, f"{axis}axis").set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", alpha=0.8)


def save(fig, destination):
    """Save PNG and SVG versions under the same stem and close the figure."""
    fig.savefig(destination.with_suffix(".png"), dpi=190, bbox_inches="tight")
    fig.savefig(destination.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def interval(ax, result, coordinate, color):
    """Draw an eligible estimate with thick 68% and thin 95% intervals at the given y value."""
    if not result["eligible"]:
        return
    lo95, hi95 = result["ci95"]
    lo68, hi68 = result["ci68"]
    ax.hlines(coordinate, lo95, hi95, color=color, alpha=0.38, lw=1.8)
    ax.hlines(coordinate, lo68, hi68, color=color, lw=5)
    ax.scatter(result["estimate"], coordinate, s=28, color=color, edgecolor="white", linewidth=0.65, zorder=3)


def overview(points, groups, edges, summary, directory):
    """Plot cumulative error and speed distributions by radius, mass ratio and magnification.

    The dashed curves combine all bins. Mark the overall error at the
    99th percentile and the speed ratio at the median.
    """
    names = {"rho": r"Source radius $\rho$", "q": r"Mass ratio $q$", "reference": r"Magnification $A_{\rm ref}$"}
    for parameter, label in names.items():
        bins = edges[parameter]
        colors = plt.get_cmap("plasma")(np.linspace(0.05, 0.8, len(bins) - 1))
        ranges = [f"{lo:.2g}–{hi:.2g}".replace("e-0", "e−").replace("e+0", "e")
                  for lo, hi in zip(bins[:-1], bins[1:])]
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.8), sharey=True, layout="constrained")
        for ax, data, key, title, xlabel, threshold, statistic, level in (
            (axes[0], points, "relative_error", "a   Relative error", r"$|A/A_{\rm ref}-1|$",
             1e-4, summary["accuracy_p99"], ACCURACY_QUANTILE),
            (axes[1], groups, "ratio", "b   Relative speed", r"$t_{\rm VBM}/t_{\rm microJAX}$",
             1, summary["speed"], 0.5),
        ):
            for i in range(len(bins) - 1):
                values = np.sort(np.maximum(data[key][in_bin(data[parameter], bins, i)], 1e-13))
                if values.size:
                    ax.step(values, np.arange(1, len(values) + 1) / len(values),
                            where="post", lw=1.5, color=colors[i], label=ranges[i])
            values = np.sort(np.maximum(data[key], 1e-13))
            ax.step(values, np.arange(1, len(values) + 1) / len(values),
                    where="post", lw=1.4, ls="--", color=INK, label="All sources")
            interval(ax, statistic, level, INK)
            ax.axvline(threshold, color=MUTED, ls="--", lw=0.9)
            log_axis(ax, "x")
            ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
            ax.set_title(title, loc="left")
            ax.set(xlabel=xlabel, ylim=(0, 1.04))
        axes[0].set_ylabel("Cumulative fraction")
        axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), title=label,
                       fontsize=8.5, title_fontsize=9, handlelength=2)
        suffix = "" if parameter == "rho" else "_" + ("magnification" if parameter == "reference" else parameter)
        save(fig, directory / ("cpu_overview" + suffix))


def parameter_maps(edges, cells, directory):
    """Map speed ratios and 99th-percentile relative errors over parameter pairs.

    Error labels are in units of ``1e-5``. Grey cells lack an eligible estimate.
    """
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.3), sharex="col", layout="constrained")
    speed_bounds = np.array([1/16, 1/8, 1/4, 1/2, 1, 2, 4, 8, 16])
    speed_cmap = ListedColormap(["#235b7c", "#5791ad", "#96becd", "#d5e4e9",
                               "#f5e4cc", "#e8bd8c", "#cc8857", "#9a532d"])
    names = {"q": r"Mass ratio $q$", "rho": r"Source radius $\rho$", "reference": r"$A_{\rm ref}$"}
    combinations = (("q", "rho"), ("reference", "rho"), ("reference", "q"))
    for row, metric in enumerate(("speed", "accuracy")):
        cmap = speed_cmap if row == 0 else plt.get_cmap("coolwarm")
        norm = BoundaryNorm(speed_bounds, cmap.N) if row == 0 else LogNorm(5e-5, 2e-4)
        for col, (x, y) in enumerate(combinations):
            ax = axes[row, col]
            matrix = np.full((len(edges[y])-1, len(edges[x])-1), np.nan)
            for cell in cells:
                if cell["metric"] == metric and cell["x"] == x and cell["y"] == y and cell["eligible"]:
                    matrix[cell["iy"], cell["ix"]] = cell["estimate"]
            ax.set_facecolor(EMPTY)
            mesh = ax.pcolormesh(edges[x], edges[y], np.ma.masked_invalid(matrix),
                                 cmap=cmap, norm=norm, shading="flat", edgecolors="white", linewidth=0.45)
            for iy, ix in np.argwhere(np.isfinite(matrix)):
                value = matrix[iy, ix]
                red, green, blue, _ = cmap(norm(value))
                color = INK if 0.2126 * red + 0.7152 * green + 0.0722 * blue > 0.55 else "white"
                label = f"{value:.2g}" if row == 0 else f"{value / 1e-5:.2g}"
                ax.text(np.sqrt(edges[x][ix:ix+2].prod()), np.sqrt(edges[y][iy:iy+2].prod()),
                        label, ha="center", va="center", fontsize=7, color=color)
            ax.set(xscale="log", yscale="log", ylabel=names[y])
            if row == 1:
                ax.set_xlabel(names[x])
            ax.xaxis.set_major_locator(LogLocator(base=10, numticks=4))
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
            title = chr(97 + row*3 + col) + (r"   $\times10^{-5}$" if row == 1 else "")
            ax.set_title(title, loc="left")
        colorbar = fig.colorbar(mesh, ax=axes[row, :], pad=0.025, fraction=0.025, aspect=22)
        if row == 0:
            colorbar.set_ticks([1/16, 1/4, 1, 4, 16])
            colorbar.ax.yaxis.set_major_formatter(FuncFormatter(ratio_label))
            colorbar.set_label(r"Median $t_{\rm VBM}/t_{\rm microJAX}$")
        else:
            colorbar.set_ticks([5e-5, 1e-4, 2e-4],
                               labels=[r"$5\times10^{-5}$", r"$10^{-4}$", r"$2\times10^{-4}$"])
            colorbar.minorticks_off()
            colorbar.set_label("99th-percentile relative error")
    save(fig, directory / "cpu_parameter_maps_ld")


def regional_intervals(cells, directory):
    """Compare speed and error intervals across the 25 mass-ratio and radius bins."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 8.8), sharey=True, layout="constrained")
    labels = [rf"$q_{{{i+1}}},\rho_{{{j+1}}}$" for j in range(5) for i in range(5)]
    for ax, metric, color in zip(axes, ("speed", "accuracy"), (ORANGE, BLUE)):
        for j in range(0, 5, 2):
            ax.axhspan(j*5-0.5, j*5+4.5, color="#f2f2f2", zorder=0)
        for cell in cells:
            if cell["metric"] == metric and cell["x"] == "q" and cell["y"] == "rho":
                interval(ax, cell, cell["iy"]*5+cell["ix"], color)
        ax.set(ylim=(24.7, -0.7), yticks=range(25), yticklabels=labels)
        log_axis(ax, "x")
        ax.set_title("a   Relative speed" if metric == "speed" else "b   Relative error", loc="left")
        if metric == "speed":
            ax.axvline(1, color=MUTED, lw=0.9, ls="--")
            ax.xaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2]))
            ax.xaxis.set_major_formatter(FuncFormatter(ratio_label))
            ax.set_xlabel(r"Median $t_{\rm VBM}/t_{\rm microJAX}$")
        else:
            lo, hi = ax.get_xlim()
            ax.set_xlim(min(lo, 3.8e-5), max(hi, 1.03e-4))
            ax.axvline(1e-4, color=MUTED, lw=0.9, ls="--")
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=6))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0e}".replace("e-0", "e−")))
            ax.set_xlabel(r"99th percentile of $|A/A_{\rm ref}-1|$")
    save(fig, directory / "cpu_regional_intervals_ld")


def main():
    """Write figures, a JSON run summary and regional statistics in JSON and CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "results/cpu/figures-benchmark/data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/cpu/figures-benchmark/figures")
    args = parser.parse_args()
    points, groups, metadata = load_data(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    edges, cells = statistics(points, groups, metadata)
    summary = {
        "coefficient": 0.5,
        "relative_error_target": TARGET,
        "bootstrap_repeats": BOOTSTRAPS,
        "bootstrap_seed": SEED,
        "minimum_configurations": MIN_CONFIGS,
        "accuracy_minimum_points": 50,
        "uncertainty": "stratified configuration-resampling stability, conditional on the grid and coverage-balanced source selection",
        "coverage": metadata["sampling"],
        "exclusions": metadata["plotted"],
        "usable_references": len(points["q"]),
        "configurations": len(np.unique(points["config_id"])),
        "matched_timing_configurations": len(groups["q"]),
        "maximum_relative_error": float(points["relative_error"].max()),
        "above_target": int(np.sum(points["relative_error"] > TARGET)),
        "speed": stat(groups, "ratio", log=True),
        "accuracy_quantile": ACCURACY_QUANTILE,
        "accuracy_p99": stat(points, "relative_error", quantile=ACCURACY_QUANTILE),
        "edges": {key: value.tolist() for key, value in edges.items()},
    }
    style()
    overview(points, groups, edges, summary, args.output_dir)
    parameter_maps(edges, cells, args.output_dir)
    regional_intervals(cells, args.output_dir)
    (args.output_dir / "plot_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (args.output_dir / "regional_statistics.json").write_text(json.dumps(cells, indent=2, allow_nan=False) + "\n")
    flat = []
    for cell in cells:
        row = {key: value for key, value in cell.items() if key not in ("ci68", "ci95")}
        for level in ("ci68", "ci95"):
            pair = cell[level] or (None, None)
            row[level + "_low"], row[level + "_high"] = pair
        flat.append(row)
    with (args.output_dir / "regional_statistics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    print(args.output_dir)


if __name__ == "__main__":
    main()
