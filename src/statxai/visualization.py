"""Publish tables and headless Matplotlib figures from verified StatXAI archives."""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from xml.etree import ElementTree

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".cache" / "matplotlib"))

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from PIL import Image

from .io import save_json, source_revision
from .metrics import top_k
from .report_data import METHODS, MODELS, build_tables, load_archives, require

matplotlib.use("Agg")
DPI = 300
INK = "#142f45"
MUTED = "#456174"
BLUE, VERMILION, TEAL, PURPLE = "#006ba6", "#bd460a", "#007964", "#804794"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#a1b1bc",
    "axes.labelpad": 9,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": "#dce5eb",
    "grid.linewidth": 0.75,
    "legend.frameon": False,
    "legend.fontsize": 10,
    "svg.hashsalt": "statxai",
    "svg.fonttype": "path",
}


def discrimination_data(pilot):
    records = pilot["records"]
    reference = next(r for r in records if r["replicate"] == 0)
    original = set(top_k(reference["methods"]["shapley"]["values"], 5))
    rows = []
    for record in records:
        if record["replicate"] == 0:
            continue
        scores = record["methods"]["shapley"]
        rows.append(
            dict(
                replicate=record["replicate"],
                auroc=record["auroc"],
                spearman=scores["spearman"],
                jaccard_5=scores["jaccard_5"],
                shared=len(original.intersection(top_k(scores["values"], 5))),
            )
        )
    return pd.DataFrame(rows)


def tied_examples(points):
    grouped = points.groupby("auroc").jaccard_5
    spread = (grouped.max() - grouped.min())[grouped.size() > 1]
    require(not spread.empty, "No tied AUROCs")
    tied = points[points.auroc == spread.idxmax()].sort_values(["jaccard_5", "replicate"])
    return tied.iloc[[0, -1]]


def selection_data(pilot_table):
    # Resolve inclusion ties in reference rank order.
    shown = pilot_table.nlargest(12, "frequency_5", keep="first")
    return shown.assign(in_reference=shown.feature.isin(pilot_table.feature.head(5)))


def runtime_data(biomedical):
    original = biomedical[biomedical.condition == "original"]
    ms = (
        original.pivot(index="model", columns="method", values="seconds").loc[
            list(MODELS), list(METHODS)
        ]
        * 1000
    )
    require(
        np.isfinite(ms.to_numpy()).all() and (ms > 0).all().all(),
        "Expected positive finite attribution times",
    )
    return ms


def simulation_series(settings, interaction, metric):
    x, group = ("rho", "n") if metric == "proxy" else ("n", "rho")
    for key, rows in settings[settings.interaction == interaction].groupby(group):
        ordered = rows.sort_values(x)
        yield key, ordered[x], ordered[metric], 2 * ordered[metric + "_mcse"]


def _heading(fig, title, subtitle):
    height = fig.get_figheight()
    fig.text(0.04, 1 - 0.22 / height, title, weight="bold", size=16, va="top")
    fig.text(0.04, 1 - 0.57 / height, subtitle, color=MUTED, size=10.5, va="top")


def _panel(title, subtitle, *, size=(9, 5.5), left=0.12, bottom=0.16, grid="y"):
    fig, ax = plt.subplots(figsize=size)
    _heading(fig, title, subtitle)
    fig.subplots_adjust(left=left, right=0.96, top=1 - 0.96 / size[1], bottom=bottom)
    ax.grid(axis=grid)
    return fig, ax


def plot_discrimination(points):
    examples = tied_examples(points)
    fig, ax = _panel(
        "Similar discrimination can accompany different rankings",
        f"100 logistic refits  ·  Highlighted refits share an evaluation AUROC of {examples.auroc.iloc[0]:.6f}",
        size=(9.5, 5.8),
        grid="x",
    )
    fig.subplots_adjust(right=0.94)
    scatter = ax.scatter(
        points.auroc,
        points.spearman,
        c=points.jaccard_5,
        cmap="viridis",
        vmin=0,
        vmax=1,
        s=53,
        edgecolors=INK,
        linewidths=0.55,
    )
    ax.set(
        xlabel="Evaluation AUROC for the benign class",
        ylabel="Spearman correlation with reference ranking",
    )
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.margins(x=0.06, y=0.07)
    for row, offset in zip(examples.itertuples(), ((-70, 19), (-90, -31)), strict=True):
        ax.annotate(
            f"Refit {row.replicate}  ·  {row.shared}/5 shared",
            (row.auroc, row.spearman),
            xytext=offset,
            textcoords="offset points",
            ha="right",
            va="center",
            size=10,
            weight="medium",
            arrowprops={"arrowstyle": "-", "color": INK, "shrinkB": 6, "lw": 1},
        )
    bar = fig.colorbar(
        scatter, ax=ax, pad=0.035, fraction=0.06, label="Top-5 Jaccard similarity"
    )
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    return fig


def _feature_panel(title, subtitle, features):
    fig, ax = _panel(title, subtitle, size=(9, 6.5), left=0.29, bottom=0.20, grid="x")
    y = np.arange(len(features))
    ax.set_yticks(y, features.feature, color=INK)
    ax.set_ylim(len(features) - 0.45, -0.55)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.spines.left.set_visible(False)
    return fig, ax, y


def plot_importance(pilot_table):
    features = pilot_table.head(12)
    fig, ax, y = _feature_panel(
        "Global importance across 100 logistic refits",
        "The 12 highest-ranked features in the reference fit",
        features,
    )
    ax.hlines(
        y + 0.17,
        features.q025,
        features.q975,
        color="#74a0b9",
        lw=2.6,
        label="2.5th–97.5th percentiles across refits",
    )
    ax.scatter(
        features["mean"],
        y + 0.17,
        color=BLUE,
        s=58,
        edgecolors="white",
        zorder=3,
        label="Refit mean",
    )
    # Separate the two symbols vertically so near-equal estimates remain visible.
    ax.scatter(
        features.reference,
        y - 0.17,
        marker="D",
        s=37,
        color=VERMILION,
        zorder=4,
        label="Reference fit",
    )
    ax.set(xlim=(0, None), xlabel="Mean absolute attribution (log-odds)")
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.015), ncols=3)
    return fig


def plot_frequency(pilot_table):
    features = selection_data(pilot_table)
    fig, ax, y = _feature_panel(
        "How often does a feature return to the top five?",
        "The 12 most frequently selected features across 100 logistic refits",
        features,
    )
    other = "#8aa5b7"
    bars = ax.barh(
        y, features.frequency_5, height=0.60, color=np.where(features.in_reference, BLUE, other)
    )
    ax.bar_label(bars, labels=[f"{v:.0%}" for v in features.frequency_5], padding=5, size=10)
    ax.set(xlim=(0, 1), xlabel="Top-five inclusion frequency")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.legend(
        handles=[
            Patch(color=BLUE, label="In the reference top five"),
            Patch(color=other, label="Outside the reference top five"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncols=2,
    )
    return fig


def plot_rank_matrix(matrix):
    fig, ax = plt.subplots(figsize=(10, 8.5))
    _heading(
        fig,
        "Feature rankings across models and methods",
        "Original reference fits  ·  30 features evaluated on the same 143 observations",
    )
    fig.subplots_adjust(left=0.295, right=0.92, bottom=0.21, top=0.89)
    negative = (matrix.to_numpy() < 0).any()
    # A mesh keeps each cell a vector path in SVG.
    mesh = ax.pcolormesh(
        matrix,
        cmap="RdBu" if negative else "Blues",
        vmin=-1 if negative else 0,
        vmax=1,
        edgecolors="white",
        linewidth=0.7,
    )
    ax.invert_yaxis()
    ax.set_aspect("equal")
    positions = np.arange(len(matrix)) + 0.5
    ax.set_xticks(
        positions, matrix.columns, rotation=44, ha="right", rotation_mode="anchor", fontsize=10
    )
    ax.set_yticks(positions, matrix.index, fontsize=10)
    ax.tick_params(length=0, pad=8, color=INK)
    ax.spines[:].set_visible(False)
    for (i, j), value in np.ndenumerate(matrix.to_numpy()):
        rgb = np.array(mesh.to_rgba(value)[:3])
        luminance = ((rgb + 0.055) / 1.055) ** 2.4 @ [0.2126, 0.7152, 0.0722]
        ax.text(
            j + 0.5,
            i + 0.5,
            f"{value:.2f}",
            ha="center",
            va="center",
            color="white" if luminance < 0.18 else "#04121f",
            size=10.5,
        )
    bar = fig.colorbar(mesh, ax=ax, fraction=0.04, pad=0.04, label="Spearman correlation")
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    return fig


def plot_simulation(settings, metric):
    proxy = metric == "proxy"
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.5), sharey=True)
    _heading(
        fig,
        "Proxy attribution as signal–proxy correlation changes"
        if proxy
        else "Feature ranking stability by training sample size",
        "Error bars show ±2 dataset-level Monte Carlo standard errors around each mean (100 datasets).",
    )
    fig.subplots_adjust(left=0.105, right=0.97, bottom=0.21, top=0.78, wspace=0.09)
    styles = [(BLUE, "o", "-"), (VERMILION, "s", "--"), (TEAL, "^", "-."), (PURPLE, "D", ":")]
    for ax, active in zip(axes, (False, True), strict=True):
        ax.set_title(
            "Interaction present" if active else "Interaction absent",
            size=12,
            pad=11,
            weight="bold",
        )
        for i, (key, x, y, error) in enumerate(simulation_series(settings, active, metric)):
            color, symbol, line = styles[i]
            ax.errorbar(
                x,
                y,
                yerr=error,
                label=f"n = {key}" if proxy else f"ρ = {key:.1f}",
                color=color,
                marker=symbol,
                ls=line,
                ms=6 if proxy else (10, 7, 6, 4.5)[i],
                mfc="white" if not proxy and i == 0 else color,
                lw=1.9,
                elinewidth=1.1,
                capsize=3.5 if proxy else 6 - i,
                capthick=1.1,
            )
        ax.set(
            xlabel="Signal–proxy correlation (ρ)" if proxy else "Training sample size",
            xticks=sorted(settings["rho" if proxy else "n"].unique()),
        )
        ax.margins(x=0.10, y=0.08)
        ax.grid(axis="y")
    axes[0].set_ylabel(
        "Mean proxy attribution (log-odds)"
        if proxy
        else "Mean Spearman correlation with reference"
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncols=4,
    )
    return fig


def plot_analytical(rows):
    fig, ax = _panel(
        "Shapley attribution to an unused feature",
        "For f(x) = x₁, observing X₂ can inform the conditional expectation of X₁.",
        bottom=0.25,
    )
    ax.plot(rows.rho, rows.theory, color=BLUE, lw=2.4, label="Conditional theory")
    ax.plot(
        rows.rho,
        rows.conditional,
        "o",
        color=BLUE,
        mfc="white",
        mew=1.9,
        ms=10,
        label="Conditional Monte Carlo",
    )
    ax.plot(
        rows.rho,
        rows.interventional,
        "s--",
        color=VERMILION,
        ms=4.5,
        lw=1.6,
        label="Interventional",
    )
    ax.set(
        xlabel="Correlation between X₁ and X₂ (ρ)",
        ylabel="Mean absolute attribution to X₂",
        xticks=rows.rho,
    )
    ax.margins(y=0.09)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.02), ncols=3)
    return fig


def plot_runtime(times):
    fig, ax = _panel(
        "Attribution time per bootstrap refit",
        "Original condition  ·  20 refits per model  ·  143 evaluation observations",
        left=0.20,
        bottom=0.25,
        grid="x",
    )
    y = np.arange(len(MODELS))
    ax.set(
        xscale="log", xlabel="Mean attribution time (milliseconds, log scale)", ylim=(2.5, -0.5)
    )
    ax.set_yticks(y, ["Logistic regression", "Random forest", "XGBoost"], color=INK)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.spines.left.set_visible(False)
    ax.set_xticks([0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1,000"])
    ax.set_xlim(min(0.1, times.min().min() / 1.2), max(1000, times.max().max() * 2.1))
    for i, (method, name) in enumerate(METHODS.items()):
        pos = y + (i - 1) * 0.22
        ax.scatter(
            times[method],
            pos,
            label=name,
            marker="os^"[i],
            color=[BLUE, VERMILION, TEAL][i],
            s=62,
        )
        for t, v in zip(times[method], pos, strict=True):
            ax.annotate(
                f"{t:.3g}",
                (t, v),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                size=9.5,
            )
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.02), ncols=3)
    return fig


def _figures(pilot, tables, analytical):
    yield "discrimination", plot_discrimination(discrimination_data(pilot))
    yield "importance", plot_importance(tables["pilot"])
    yield "frequency", plot_frequency(tables["pilot"])
    yield "rank_matrix", plot_rank_matrix(tables["rank_correlations"])
    yield "proxy", plot_simulation(tables["simulation"], "proxy")
    yield "sample_size", plot_simulation(tables["simulation"], "spearman")
    yield "analytical", plot_analytical(analytical)
    yield "runtime", plot_runtime(runtime_data(tables["biomedical"]))


def _save_figure(fig, stem):
    png, svg = stem.with_suffix(".png"), stem.with_suffix(".svg")
    try:
        fig.savefig(png, dpi=DPI)
        fig.savefig(svg, metadata={"Date": None})
    finally:
        plt.close(fig)
    # AppKit drops glyph scaling when a <use> also carries its own translation.
    vector = re.sub(
        r'(<use xlink:href="#DejaVuSans[^"]+") transform="(translate\([^)]+\))"/>',
        r'<g transform="\2">\1/></g>',
        svg.read_text(encoding="utf-8"),
    )
    lines = vector.splitlines()
    svg.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")
    verify_figure(stem)


def verify_figure(stem):
    png, svg = stem.with_suffix(".png"), stem.with_suffix(".svg")
    with Image.open(png) as image:
        require(
            image.format == "PNG" and all(round(x) == DPI for x in image.info["dpi"]),
            f"Invalid {png.name}",
        )
        image.verify()
    root = ElementTree.parse(svg).getroot()
    require(
        root.find(".//{*}path") is not None and root.find(".//{*}image") is None,
        f"Invalid vector output {svg.name}",
    )
    ids = {node.get("id") for node in root.iter() if node.get("id")}
    for node in root.iter():
        for key, value in node.attrib.items():
            if key.rsplit("}", 1)[-1] == "href" and value.startswith("#"):
                require(value[1:] in ids, f"Missing reference {value} in {svg.name}")
            for target in re.findall(r"url\(#([^)]+)\)", value):
                require(target in ids, f"Missing reference {target} in {svg.name}")


def _hashes(root, paths):
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths}


def _stage(folder, pilot, tables, analytical):
    (folder / "tables").mkdir()
    (folder / "figures").mkdir()
    for name, table in tables.items():
        path = folder / "tables" / f"{name}.csv"
        matrix = name == "rank_correlations"
        table.to_csv(path, index=matrix)
        saved = pd.read_csv(path, float_precision="round_trip", index_col=0 if matrix else None)
        require(table.equals(saved) and saved.notna().all().all(), f"Invalid table {name}")
    with matplotlib.rc_context(STYLE):
        for name, fig in _figures(pilot, tables, analytical):
            _save_figure(fig, folder / "figures" / name)
    outputs = sorted(p.relative_to(folder).as_posix() for p in folder.glob("*/*"))
    require(len(outputs) == 23, "Incomplete report")
    return _hashes(folder, outputs)


def _check_destination(output, replace):
    paths = [output / name for name in ("tables", "figures", "manifest.json")]
    if output.is_symlink() or any(p.is_symlink() for p in paths):
        raise ValueError("Refusing a symlinked report destination")
    if not any(p.exists() for p in paths):
        return None
    if not replace:
        raise FileExistsError(
            f"Reports already exist in {output}. Choose a fresh --output or use --replace."
        )
    if not paths[-1].is_file():
        raise ValueError("Cannot replace reports without a manifest")
    manifest = json.loads(paths[-1].read_bytes())
    if not isinstance(manifest, dict) or not all(
        isinstance(manifest.get(key), dict) and manifest[key]
        for key in ("input_sha256", "source_sha256", "output_sha256")
    ):
        raise ValueError("Invalid report manifest")
    return manifest["output_sha256"]


def _publish(stage, output, previous, hashes):
    output.mkdir(parents=True, exist_ok=True)
    # Reserve the destination across writers. A hard stop leaves a visible recovery directory.
    backup = output / ".statxai-publish"
    backup.mkdir()
    files = [*hashes, "manifest.json"]
    installed = []
    created = []
    replacing = False
    try:
        require(
            _check_destination(output, previous is not None) == previous, "Destination changed"
        )
        if previous is not None:
            require(
                previous.keys() == hashes.keys()
                and all(
                    (output / p).is_file() and not (output / p).is_symlink() for p in hashes
                )
                and _hashes(output, hashes) == previous,
                "Refusing to replace modified or incomplete reports",
            )
            # Preserve a complete old generation before removing the completion marker.
            for name in files:
                (backup / name).parent.mkdir(parents=True, exist_ok=True)
                (backup / name).hardlink_to(output / name)
            replacing = True
            (output / "manifest.json").unlink()
        for name in files:
            target = output / name
            if not target.parent.exists():
                target.parent.mkdir()
                created.append(target.parent)
            if replacing and name != "manifest.json":
                (stage / name).replace(target)
            else:
                target.hardlink_to(stage / name)
            installed.append(name)
    except BaseException:
        # A failed rollback must leave the backup available outside the staging directory.
        if replacing:
            for name in files:
                recovery = stage / "restore"
                recovery.hardlink_to(backup / name)
                recovery.replace(output / name)
                # A rename between links to the same inode may be a no-op.
                recovery.unlink(missing_ok=True)
        else:
            for name in reversed(installed):
                (output / name).unlink()
            for directory in created:
                if not any(directory.iterdir()):
                    directory.rmdir()
        shutil.rmtree(backup)
        raise
    shutil.rmtree(backup)


def generate(results=Path("results"), output=Path("reports"), *, replace=False):
    start = perf_counter()
    started = datetime.now(UTC).isoformat()
    require(not Path(output).is_symlink(), "Refusing a symlinked report destination")
    results, output = Path(results).resolve(), Path(output).resolve()
    require(
        not results.is_relative_to(output) and not output.is_relative_to(results),
        "Keep results and reports in separate directories",
    )
    previous = _check_destination(output, replace)
    revision = source_revision()
    pilot, runs, settings, analytical, inputs = load_archives(results)
    tables = build_tables(pilot, runs, settings)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, suffix=".tmp") as temp:
        stage = Path(temp)
        hashes = _stage(stage, pilot, tables, analytical)
        require(_hashes(results, inputs) == inputs, "Input archives changed while rendering")
        source = Path(__file__).parent
        manifest = {
            "started_at_utc": started,
            **revision,
            "source_sha256": _hashes(
                source,
                [
                    "__init__.py",
                    "io.py",
                    "metrics.py",
                    "validation.py",
                    "report_data.py",
                    "visualization.py",
                ],
            ),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                name: version(name)
                for name in (
                    "statxai",
                    "numpy",
                    "pandas",
                    "matplotlib",
                    "pillow",
                    "scipy",
                    "scikit-learn",
                    "pyyaml",
                )
            },
            "backend": matplotlib.get_backend(),
            "png_dpi": DPI,
            "input_sha256": inputs,
            "output_sha256": hashes,
            "seconds": perf_counter() - start,
        }
        save_json(stage / "manifest.json", manifest)
        _publish(stage, output, previous, hashes)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    parser.add_argument(
        "--replace", action="store_true", help="Replace an intact, previously generated report"
    )
    args = parser.parse_args()
    try:
        manifest = generate(args.results, args.output, replace=args.replace)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    print(
        f"Published 7 tables and 8 PNG/SVG pairs in {args.output} ({manifest['seconds']:.3f} s)"
    )


if __name__ == "__main__":
    main()
