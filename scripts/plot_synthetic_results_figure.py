#!/usr/bin/env python
"""Results figure for a multi-seed synthetic run.

Top rows: group trajectories of each condition vs ground truth, at most 4 panels
per row. Bottom row: model fit (R² and
MAE, train and test), recovery of all model parameters except acceleration
factors, and recovery of acceleration factors by number of visits.

Expects the outputs of ``collect_seed_metrics.py`` in ``<results-dir>/figures``
(with the "_shifted" recovery metrics of ``get_metrics.py``).
"""

from pathlib import Path

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

# scripts directory (on sys.path when running this script)
from plot_fedbiomed_comparison_seeds import (
    DATASETS,
    DNAME_FIGURES,
    LEGEND_HEADERS,
    DatasetSpec,
    draw_group_trajectories,
    find_seed_files,
    find_tag_dirs,
    get_group_trajectories_legend,
    load_fitted_model,
    load_ground_truth,
    prepare_group_trajectories,
)
from scipy.stats import spearmanr

from fl_prog.metrics import LABEL_TRAIN, average_over_biomarkers, get_fit_sets
from fl_prog.plotting import get_categorical_palette, save_fig_formats
from fl_prog.results import (
    estimated_params_by_setup,
    get_subjects,
    load_df_data,
    load_json_data,
    true_params_by_subject,
)
from fl_prog.utils.constants import CLICK_CONTEXT_SETTINGS
from fl_prog.utils.io import load_json

DEFAULT_DATASET = "synthetic"
DEFAULT_DPATH_RESULTS = Path("results") / "2026_11_11-with-shifted"
FIG_WIDTH = 14.83
# figure height = rows of trajectory panels * TRAJECTORY_ROW_HEIGHT + BOTTOM_HEIGHT
TRAJECTORY_ROW_HEIGHT = 3.75
BOTTOM_HEIGHT = 3.6
MAX_TRAJECTORY_PANELS_PER_ROW = 4
CONTEXT = "talk"
FONT_SCALE = 0.8  # talk context, scaled down to fit one slide
N_YTICKS = 3

FIT_METRICS = {"r2_score": "R²", "mean_absolute_error": "MAE"}
# fit panels: per model, the train box, then the test boxes from light to dark
FIT_SHADE_TRAIN = 0.7  # amount of white blended into the model color
FIT_SHADES_TEST = (0.45, 0.0)  # lightest (smallest N) to darkest (largest N)
FIT_BOX_STEP = 0.9  # distance between the boxes of a model
FIT_MODEL_GAP = 0.6  # extra distance between models
# relative errors of the biomarker parameters, in one panel: (set name, metric) ->
# label (x0 after removing the arbitrary time origin; k_j, s_j, sigma_j do not
# depend on it)
RELATIVE_ERROR_METRICS = {
    ("recovery_per_biomarker", "scaling_factors_mean_abs_relative_error"): r"$s_j$",
    ("recovery_per_biomarker", "k_values_mean_abs_relative_error"): r"$k_j$",
    ("recovery_per_biomarker", "sigma_mean_abs_relative_error"): r"$\sigma_j$",
}
RELATIVE_ERROR_TITLE = ", ".join(RELATIVE_ERROR_METRICS.values()) + " recovery"
LABEL_RELATIVE_ERROR = "Relative error"
# errors in months, one panel each (after removing the arbitrary time origin; a
# relative error would depend on it): (set name, metric) -> title. Midpoints m_j
# of all biomarkers, time shifts tau_i of held-out subjects
MONTHS_METRICS = {
    ("recovery_per_biomarker_shifted", "x0_values_mae"): r"$m_j$ recovery",
    ("recovery_per_subject_test_shifted", "time_shifts_mae"): r"$\tau_i$ recovery",
}
MONTHS_PER_MODEL_TIME = 96
LABEL_MONTHS_ERROR = "MAE (months)"
ACCELERATION_TITLE = r"$\alpha_i$ recovery"
# number of timepoints per subject (at most 11; subjects with one timepoint have no
# acceleration estimate). Only ~3-10 training subjects per seed have 11 timepoints
VISIT_BINS = {str(n): (n, n) for n in range(2, 12)}
LABEL_FEDBIOMED_CENTRALIZED = "Fed-BioMed centralized"


def get_conditions(spec: DatasetSpec) -> dict[str, str]:
    """Map each Fed-BioMed model label to its condition in ``spec``, in plotting
    order."""
    return {
        LABEL_FEDBIOMED_CENTRALIZED: spec.condition_centralized,
        **{
            f"Fed-BioMed {label}": condition
            for condition, label in spec.conditions_federated.items()
        },
    }


def get_models(spec: DatasetSpec) -> dict[str, str]:
    """Map each Fed-BioMed model label in ``spec`` to its short label."""
    return {
        model: spec.condition_labels[condition]
        for model, condition in get_conditions(spec).items()
    }


# default models
MODELS = get_models(DATASETS[DEFAULT_DATASET])


# legend color boxes: outline width relative to the default (patch.linewidth)
LEGEND_PATCH_LINEWIDTH_FACTOR = 0.5


def _thin_legend_patches(legend, factor: float = LEGEND_PATCH_LINEWIDTH_FACTOR):
    """Thinner outlines for the color boxes of a legend."""
    for handle in legend.legend_handles:
        if isinstance(handle, Patch):
            handle.set_linewidth(plt.rcParams["patch.linewidth"] * factor)


def _lighten(color, amount: float = 0.55):
    rgb = np.array(to_rgb(color))
    return tuple(rgb + (1 - rgb) * amount)


def _boxes(ax, groups: list[tuple[float, np.ndarray, tuple]], width: float = 0.7):
    """Box (no outliers) plus jittered points at each position."""
    rng = np.random.default_rng(0)
    for position, values, color in groups:
        ax.boxplot(
            values,
            positions=[position],
            widths=width,
            patch_artist=True,
            showfliers=False,
            boxprops={"facecolor": color, "edgecolor": "0.25", "linewidth": 1},
            medianprops={"color": "0.25", "linewidth": 1.5},
            whiskerprops={"color": "0.25", "linewidth": 1},
            capprops={"color": "0.25", "linewidth": 1},
        )
        ax.scatter(
            position + rng.uniform(-width / 5, width / 5, len(values)),
            values,
            s=6,
            color="0.15",
            alpha=0.6,
            linewidth=0,
            zorder=3,
        )
    ax.set_xticks([])
    ax.set_xlim(-0.6, max(p for p, _, _ in groups) + 0.6)


def _values(df: pd.DataFrame, **conditions) -> np.ndarray:
    mask = np.ones(len(df), dtype=bool)
    for col, value in conditions.items():
        mask &= (df[col] == value).to_numpy()
    return df.loc[mask, "value"].to_numpy()


def get_fit_shades(set_names: list[str]) -> dict[str, float]:
    """Map each set label to the amount of white blended into the model color.

    Train is lightest, then the other sets go from light to dark.
    """
    test_sets = [s for s in set_names if s != LABEL_TRAIN]
    shades_test = np.linspace(*FIT_SHADES_TEST, len(test_sets))
    return {LABEL_TRAIN: FIT_SHADE_TRAIN, **dict(zip(test_sets, shades_test))}


def legend_row_major(
    handles: list, labels: list[str], n_rows: int
) -> tuple[list, list[str], int]:
    """Reorder legend entries so that they read row by row.

    Returns the handles, labels and number of columns.
    """
    n_cols = -(-len(labels) // n_rows)
    order = [
        i_row * n_cols + i_col
        for i_col in range(n_cols)
        for i_row in range(n_rows)
        if i_row * n_cols + i_col < len(labels)
    ]
    return [handles[i] for i in order], [labels[i] for i in order], n_cols


def get_fit_legend(set_names: list[str], color="0.45") -> tuple[list, list[str]]:
    """Return legend handles and labels showing the shade of each set."""
    shades = get_fit_shades(set_names)
    handles = [
        Patch(facecolor=_lighten(color, shades[s]), edgecolor="0.25") for s in set_names
    ]
    return handles, set_names


def _plot_fit(
    axes,
    df_fit: pd.DataFrame,
    palette: dict,
    models=MODELS,
    forecast_after: int | None = None,
) -> list[str]:
    """Draw one box per model and set on each axis, one axis per fit metric.

    Returns the set labels.
    """
    df_fit, set_names = get_fit_sets(df_fit, forecast_after=forecast_after)
    shades = get_fit_shades(set_names)
    model_step = len(set_names) * FIT_BOX_STEP + FIT_MODEL_GAP
    for ax, (metric, title) in zip(axes, FIT_METRICS.items()):
        groups = []
        for i_model, model in enumerate(models):
            for i_set, set_name in enumerate(set_names):
                groups.append(
                    (
                        model_step * i_model + FIT_BOX_STEP * i_set,
                        _values(df_fit, model=model, metric=metric, set_name=set_name),
                        _lighten(palette[model], shades[set_name]),
                    )
                )
        _boxes(ax, groups, width=0.8)
        ax.set_title(title, fontweight="bold")
    return set_names


def get_trajectory_grid_shape(n_panels: int) -> tuple[int, int]:
    """Return the rows and columns of a grid of ``n_panels`` trajectory panels."""
    n_rows = -(-n_panels // MAX_TRAJECTORY_PANELS_PER_ROW)
    return n_rows, -(-n_panels // n_rows)


def wrap_plus(title: str) -> str:
    """Start a new line before each " + " in ``title``."""
    return title.replace(" + ", "\n+ ")


def draw_trajectory_grid(subfig, trajectories, format_title=wrap_plus):
    """Draw the group trajectory panels in a grid on ``subfig``, with titles
    passed through ``format_title``.

    The legend goes in the first empty grid slot, or to the right of the grid.
    """
    n_panels = len(trajectories.panels)
    n_rows, n_cols = get_trajectory_grid_shape(n_panels)
    axes_grid = subfig.subplots(n_rows, n_cols, sharex=True, sharey=True, squeeze=False)
    axes = list(axes_grid.flat[:n_panels])
    draw_group_trajectories(
        axes,
        trajectories,
        linewidth=1,
        linewidth_mean=2.5,
        title_fontsize=plt.rcParams["axes.titlesize"],
    )
    ylabel = axes[0].get_ylabel()
    for i_panel, ax in enumerate(axes):
        ax.title.set_text(format_title(ax.get_title()))
        ax.set_ylabel(ylabel if i_panel % n_cols == 0 else "")
        # x labels on the lowest panel of each column
        if i_panel + n_cols < n_panels:
            ax.set_xlabel("")
        else:
            ax.set_xlabel("Months")
            ax.tick_params(labelbottom=True)
    handles, labels = get_group_trajectories_legend(trajectories, linewidth=2)
    legend_kwargs = {
        "handlelength": 1.5,
        "labelspacing": 0.25,
        "fontsize": "small",
        "frameon": False,
    }
    axes_empty = axes_grid.flat[n_panels:]
    for ax in axes_empty:
        ax.axis("off")
    if len(axes_empty):
        legend = axes_empty[0].legend(
            handles, labels, loc="center left", **legend_kwargs
        )
    else:
        legend = subfig.legend(
            handles, labels, loc="outside right center", **legend_kwargs
        )
    for text in legend.get_texts():
        if text.get_text() in LEGEND_HEADERS:
            text.set_fontweight("bold")


def add_models_legend(subfig, models: dict, palette: dict, set_names: list[str]):
    """Add a legend below ``subfig``: models in the first rows, set shades in the
    last row."""
    handles_sets, labels_sets = get_fit_legend(set_names)
    handles_models = [
        Patch(facecolor=palette[model], edgecolor="0.25") for model in models
    ]
    labels_models = list(models.values())
    n_cols = len(labels_sets)
    rows = [
        (handles_models[i : i + n_cols], labels_models[i : i + n_cols])
        for i in range(0, len(labels_models), n_cols)
    ] + [(handles_sets, labels_sets)]
    handles, labels = [], []
    for handles_row, labels_row in rows:
        n_blank = n_cols - len(labels_row)
        handles += handles_row + [Patch(visible=False)] * n_blank
        labels += labels_row + [""] * n_blank
    handles, labels, n_cols = legend_row_major(handles, labels, n_rows=len(rows))
    legend = subfig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=n_cols,
        fontsize="small",
        handlelength=1,
        columnspacing=1,
        frameon=False,
    )
    _thin_legend_patches(legend)


def _plot_recovery(
    ax_relative, axes_months, df_recovery: pd.DataFrame, palette, models=MODELS
):
    """Relative errors of the biomarker scale parameters (one group of boxes per
    parameter), then errors in months (midpoints, time shifts), one panel each."""
    n_models = len(models)
    groups = []
    for i_param, (set_name, metric) in enumerate(RELATIVE_ERROR_METRICS):
        for i_model, model in enumerate(models):
            groups.append(
                (
                    i_param * (n_models + 1) + i_model,
                    _values(df_recovery, model=model, set_name=set_name, metric=metric),
                    palette[model],
                )
            )
    _boxes(ax_relative, groups)
    ax_relative.set_xticks(
        [
            i_param * (n_models + 1) + (n_models - 1) / 2
            for i_param in range(len(RELATIVE_ERROR_METRICS))
        ],
        list(RELATIVE_ERROR_METRICS.values()),
    )
    ax_relative.tick_params(axis="x", length=0)
    ax_relative.set_ylim(bottom=0)
    ax_relative.set_ylabel(LABEL_RELATIVE_ERROR)
    ax_relative.set_title(RELATIVE_ERROR_TITLE, fontweight="bold")

    for i_ax, (ax, ((set_name, metric), title)) in enumerate(
        zip(axes_months, MONTHS_METRICS.items())
    ):
        _boxes(
            ax,
            [
                (
                    i_model,
                    _values(df_recovery, model=model, set_name=set_name, metric=metric)
                    * MONTHS_PER_MODEL_TIME,
                    palette[model],
                )
                for i_model, model in enumerate(models)
            ],
        )
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(bottom=0)
        if i_ax == 0:
            ax.set_ylabel(LABEL_MONTHS_ERROR)


def get_df_accel_by_visits(
    fpaths_json: dict[int, dict[str, Path]], conditions: dict[str, str]
) -> pd.DataFrame:
    """Spearman correlation between true and estimated acceleration factors of the
    training subjects, by number of visits (seed x model x visit bin).

    ``conditions``: model label -> condition (see ``get_conditions``).
    """
    rows = []
    for seed, fpaths in fpaths_json.items():
        for model, condition in conditions.items():
            json_results = load_json(fpaths[condition])
            json_data = load_json_data(json_results)
            subjects_by_node = json_data["subjects_by_node"]
            setup = condition.split("-")[-1]
            accel_true = true_params_by_subject(
                subjects_by_node, json_data["params"]
            ).acceleration_factors
            accel_est = estimated_params_by_setup(json_results, subjects_by_node)[
                setup
            ].acceleration_factors
            cols = json_data["cols"]
            fpath_data = Path(json_results["settings"]["fpath_config"])
            df_data = load_df_data(
                fpath_data.parent, json_results["settings"]["tag"], cols
            )
            n_visits = (
                df_data.groupby(cols["col_subject"])
                .size()
                .reindex(get_subjects(subjects_by_node))
                .to_numpy()
            )
            for label, (low, high) in VISIT_BINS.items():
                mask = (n_visits >= low) & (n_visits <= high)
                rows.append(
                    {
                        "seed": seed,
                        "model": model,
                        "n_visits": label,
                        "n_subjects": int(mask.sum()),
                        "spearman_r": spearmanr(
                            accel_true[mask], accel_est[mask]
                        ).statistic,
                    }
                )
    return pd.DataFrame(rows)


def _plot_accel_by_visits(ax, df_accel: pd.DataFrame, palette: dict, models=MODELS):
    x = np.arange(len(VISIT_BINS))
    offsets = np.linspace(-0.15, 0.15, len(models))
    for offset, model in zip(offsets, models):
        df_summary = (
            df_accel.query("model == @model")
            .groupby("n_visits")["spearman_r"]
            .agg(["mean", "std"])
            .reindex(list(VISIT_BINS))
        )
        ax.errorbar(
            x + offset,
            df_summary["mean"],
            yerr=df_summary["std"],
            color=palette[model],
            marker="o",
            markersize=5,
            linewidth=1.5,
            elinewidth=1,
            capsize=0,
        )
    # tick at every number of timepoints, label every other one (space)
    ax.set_xticks(
        x, [label if i % 2 == 0 else "" for i, label in enumerate(VISIT_BINS)]
    )
    ax.set_xlabel("N timepoints")
    ax.set_ylabel("Spearman \u03c1")
    ax.set_ylim(0, 1)
    ax.set_title(ACCELERATION_TITLE, fontweight="bold")


def plot_synthetic_results_figure(
    dataset: str,
    dpath_results: Path,
    dpath_out: Path | None,
    xlim_percentile: float,
    forecast_after: int | None = None,
):
    spec = DATASETS[dataset]
    suffix = f"-{spec.tag_prefix}"
    dpath_figures = dpath_results / DNAME_FIGURES
    dpath_out = dpath_out or dpath_figures

    # data
    dpaths_tag = dict(sorted(find_tag_dirs(dpath_results, spec).items()))
    fpaths_json = {
        seed: find_seed_files(dpaths_split, seed, spec)
        for seed, dpaths_split in dpaths_tag.items()
    }
    print(f"Seeds: {list(fpaths_json)}")
    fitted_models = {
        seed: {
            condition: load_fitted_model(
                fpath,
                spec.condition_setups[condition],
                time_scale=spec.time_scale,
                align_translation=True,
            )
            for condition, fpath in fpaths.items()
        }
        for seed, fpaths in fpaths_json.items()
    }
    json_ground_truth = load_ground_truth(
        next(iter(fpaths_json.values()))[spec.condition_centralized]
    )
    biomarker_labels = {
        col: f"Biomarker {i}"
        for i, col in enumerate(json_ground_truth["cols"]["cols_biomarker"], start=1)
    }
    sns.set_theme(context=CONTEXT, style="ticks", font_scale=FONT_SCALE)
    trajectories = prepare_group_trajectories(
        fitted_models,
        spec,
        json_ground_truth=json_ground_truth,
        biomarker_labels=biomarker_labels,
        xlim_percentile=xlim_percentile,
    )
    # "all": mean of the per-biomarker metrics (also for older pooled results)
    df_fit = average_over_biomarkers(
        pd.read_csv(dpath_figures / f"fit_metrics-seeds{suffix}-all.tsv", sep="\t")
    ).query("col_biomarker == 'all'")
    df_recovery = pd.read_csv(
        dpath_figures / f"param_recovery-seeds{suffix}-all.tsv", sep="\t"
    ).query("col_biomarker == 'all'")
    df_accel = get_df_accel_by_visits(fpaths_json, get_conditions(spec))
    fpath_accel = dpath_out / f"accel_recovery_by_visits{suffix}.tsv"
    fpath_accel.parent.mkdir(parents=True, exist_ok=True)
    df_accel.to_csv(fpath_accel, sep="\t", index=False)
    print(f"Saved acceleration recovery by visits to {fpath_accel}")

    # figure
    models = get_models(spec)
    palette = dict(zip(models, get_categorical_palette(list(models)).values()))
    height_top = get_trajectory_grid_shape(len(trajectories.panels))[0] * (
        TRAJECTORY_ROW_HEIGHT
    )
    fig = plt.figure(
        figsize=(FIG_WIDTH, height_top + BOTTOM_HEIGHT), layout="constrained"
    )
    subfig_top, subfig_bottom = fig.subfigures(
        2, 1, height_ratios=[height_top, BOTTOM_HEIGHT]
    )
    draw_trajectory_grid(subfig_top, trajectories)

    n_fit = len(FIT_METRICS)
    axes_bottom = subfig_bottom.subplots(
        1,
        n_fit + 2 + len(MONTHS_METRICS),
        gridspec_kw={
            "width_ratios": [2.2] * n_fit + [2.6] + [1.1] * len(MONTHS_METRICS) + [2.2]
        },
    )
    set_names = _plot_fit(
        axes_bottom[:n_fit],
        df_fit,
        palette,
        models=models,
        forecast_after=forecast_after,
    )
    _plot_recovery(
        axes_bottom[n_fit],
        axes_bottom[n_fit + 1 : n_fit + 1 + len(MONTHS_METRICS)],
        df_recovery,
        palette,
        models=models,
    )
    _plot_accel_by_visits(axes_bottom[-1], df_accel, palette, models=models)
    for ax in axes_bottom:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=N_YTICKS))
        ax.title.set_fontsize("medium")

    add_models_legend(subfig_bottom, models, palette, set_names)
    sns.despine(fig)

    save_fig_formats(fig, dpath_out / f"results_figure{suffix}", bbox_inches=None)
    plt.close(fig)


@click.command(context_settings=CLICK_CONTEXT_SETTINGS)
@click.option(
    "--dataset",
    type=click.Choice([d for d in DATASETS if DATASETS[d].has_ground_truth]),
    default=DEFAULT_DATASET,
    show_default=True,
)
@click.option(
    "--results-dir",
    "dpath_results",
    type=click.Path(path_type=Path, file_okay=False, exists=True),
    default=DEFAULT_DPATH_RESULTS,
    show_default=True,
    help="Dated results directory with the seed summaries in figures/.",
)
@click.option(
    "--output-dir",
    "dpath_out",
    type=click.Path(path_type=Path, file_okay=False),
    default=None,
    help="Output directory. Default: <results-dir>/figures.",
)
@click.option(
    "--xlim-percentile",
    type=click.FloatRange(0, 100, min_open=True),
    default=99,
    show_default=True,
    help="Trajectory x-axis ends at this percentile of the centralized models' "
    "shifted visit times.",
)
@click.option(
    "--forecast-after",
    type=click.IntRange(min=1),
    default=None,
    help="Plot test scores of forecasts after the first K visits. "
    "Default: the largest K in the results.",
)
def main(**params):
    plot_synthetic_results_figure(**params)


if __name__ == "__main__":
    main()
