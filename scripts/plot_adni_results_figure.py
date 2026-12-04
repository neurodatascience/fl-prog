#!/usr/bin/env python
"""Results figure for the multi-seed ADNI run (``run_adni_seeds.sh``).

Top rows: group trajectories of each federated condition vs the centralized fit
(see ``plot_fedbiomed_comparison_seeds.py``), at most 4 panels per row. Bottom:
model fit (R² and MAE, train and test subjects) and estimated time shifts of one
seed by condition and diagnosis group, in one row for up to 4 conditions
(centralized included), otherwise in two rows. Train subjects are shown lighter
than test subjects.

Expects the outputs of ``collect_seed_metrics.py`` in ``<results-dir>/figures``.
"""

import dataclasses
import re
from pathlib import Path

import click
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import MaxNLocator

# scripts directory (on sys.path when running this script)
from plot_fedbiomed_comparison_seeds import (
    DATASETS,
    DNAME_FIGURES,
    DatasetSpec,
    draw_time_shifts,
    find_seed_files,
    find_tag_dirs,
    load_fitted_model,
    prepare_group_trajectories,
)
from plot_synthetic_results_figure import (
    BOTTOM_HEIGHT,
    CONTEXT,
    FIG_WIDTH,
    FIT_METRICS,
    FONT_SCALE,
    N_YTICKS,
    TRAJECTORY_ROW_HEIGHT,
    _plot_fit,
    _thin_legend_patches,
    add_models_legend,
    draw_trajectory_grid,
    get_models,
    get_trajectory_grid_shape,
)
from scipy.stats import pearsonr

from fl_prog.metrics import average_over_biomarkers
from fl_prog.plotting import get_categorical_palette, save_fig_formats, wrap_label
from fl_prog.results import COL_SET_NAME, COL_SUBJECT, COL_TIME_SHIFT
from fl_prog.utils.constants import ADNI_CONDITION_LABELS, CLICK_CONTEXT_SETTINGS
from fl_prog.utils.io import DEFAULT_DPATH_RESULTS

DATASET = "adni"
DEFAULT_DPATH_RESULTS_ADNI = (
    Path(DEFAULT_DPATH_RESULTS).resolve().parents[1] / "fl-prog/results/2026_11_08"
)
DEFAULT_SEED_TIME_SHIFTS = 1
FNAME_FIT = "fit_metrics-seeds-all.tsv"
FNAME_OUT = "results_figure-adni"

# conditions (centralized included) that fit next to the fit panels in one row
MAX_CONDITIONS_ONE_ROW = 4
# row heights (inches) when the fit and time shift panels are in separate rows
# (the time shift row also holds the shared legend)
FIT_ROW_HEIGHT = 3.0
TIME_SHIFTS_ROW_HEIGHT = 5.0
# line widths (characters) of wrapped condition labels
WIDTH_TITLE = 26
WIDTH_TICK_LABEL = 16
# biomarker column -> label (FreeSurfer names to plain names)
HEMISPHERES = {"Left": "Left", "Right": "Right", "lh": "Left", "rh": "Right"}
PATTERN_VOLUME = re.compile(r"^(?P<hemi>Left|Right)-Hippocampus$")
PATTERN_THICKNESS = re.compile(r"^(?P<hemi>lh|rh)_(?P<region>.+)_thickness$")
TIME_SHIFTS_LIGHT_SET = "train"
# sets in the time shift panel
SET_NAMES_TIME_SHIFTS = ["train", "test"]
TIME_SHIFTS_TITLE = r"Estimated time shifts ($\boldsymbol{\tau}_\mathbf{i}$)"
# Pearson correlation of each federated model's time shifts with the centralized
# model's (same seed), separately for train and test subjects
LABEL_CORRELATION = "Pearson r vs\ncentralized:"
FORMAT_CORRELATION = r"$r_\mathrm{{{set_name}}}$ = {r:.2f}"
YLIM_TOP_FACTOR = 1.2  # room above the boxes for the correlations


def get_biomarker_label(col: str) -> str:
    """e.g. Left-Hippocampus -> Left hippocampal volume, lh_entorhinal_thickness ->
    Left entorhinal cortex thickness; other names are unchanged."""
    if match := PATTERN_VOLUME.match(col):
        return f"{HEMISPHERES[match['hemi']]} hippocampal volume"
    if match := PATTERN_THICKNESS.match(col):
        return f"{HEMISPHERES[match['hemi']]} {match['region']} cortex thickness"
    return col


def select_conditions(spec: DatasetSpec, conditions: tuple[str, ...]) -> DatasetSpec:
    """Keep only the federated ``conditions`` (data splits) of ``spec``, in
    plotting order. Keep all of them if ``conditions`` is empty."""
    if not conditions:
        return spec
    keep = {
        key
        for key, split in spec.condition_splits.items()
        if split in conditions and key in spec.conditions_federated
    }
    return dataclasses.replace(
        spec,
        conditions_federated={
            key: label
            for key, label in spec.conditions_federated.items()
            if key in keep
        },
        condition_splits={
            key: split
            for key, split in spec.condition_splits.items()
            if key in keep or key == spec.condition_centralized
        },
    )


def get_time_shift_correlations(
    df_subject: pd.DataFrame, spec
) -> dict[str, dict[str, float]]:
    """Pearson correlation between each federated model's time shifts and the
    centralized model's: federated condition -> set name (train/test) -> r."""
    correlations = {condition: {} for condition in spec.conditions_federated}
    for set_name in SET_NAMES_TIME_SHIFTS:
        df_wide = (
            df_subject.query(f"{COL_SET_NAME} == @set_name")
            .pivot(index=COL_SUBJECT, columns="condition", values=COL_TIME_SHIFT)
            .dropna()
        )
        for condition in spec.conditions_federated:
            correlations[condition][set_name] = pearsonr(
                df_wide[spec.condition_centralized], df_wide[condition]
            ).statistic
    return correlations


def _annotate_correlations(ax, df_subject: pd.DataFrame, spec):
    """Correlations with the centralized model (train and test subjects) above each
    federated condition."""
    correlations = get_time_shift_correlations(df_subject, spec)
    for condition, rs in correlations.items():
        print(
            f"Time shift Pearson r ({condition} vs centralized): "
            + ", ".join(f"{set_name} {r:.4f}" for set_name, r in rs.items())
        )
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, bottom + (top - bottom) * YLIM_TOP_FACTOR)
    conditions = list(spec.condition_labels)
    kwargs = {
        "transform": ax.get_xaxis_transform(),
        "ha": "center",
        "va": "top",
        "fontsize": "small",
    }
    ax.text(
        conditions.index(spec.condition_centralized), 0.98, LABEL_CORRELATION, **kwargs
    )
    for condition, rs in correlations.items():
        text = "\n".join(
            FORMAT_CORRELATION.format(set_name=set_name, r=r)
            for set_name, r in rs.items()
        )
        ax.text(conditions.index(condition), 0.98, text, **kwargs)


def plot_adni_results_figure(
    dpath_results: Path,
    dpath_out: Path | None,
    seed_time_shifts: int,
    xlim_percentile: float,
    overwrite: bool,
    conditions: tuple[str, ...] = (),
    forecast_after: int | None = None,
):
    spec = select_conditions(DATASETS[DATASET], conditions)
    dpath_figures = dpath_results / DNAME_FIGURES
    dpath_out = dpath_out or dpath_figures
    fpath_out = dpath_out / FNAME_OUT  # without extension
    fpaths_existing = [
        fpath_out.with_name(f"{FNAME_OUT}.{fmt}")
        for fmt in ("png", "svg")
        if fpath_out.with_name(f"{FNAME_OUT}.{fmt}").exists()
    ]
    if fpaths_existing and not overwrite:
        raise click.ClickException(f"{fpaths_existing} exist(s), use --overwrite")

    # data
    dpaths_tag = dict(sorted(find_tag_dirs(dpath_results, spec).items()))
    if seed_time_shifts not in dpaths_tag:
        raise click.ClickException(f"No results for seed {seed_time_shifts}")
    fpaths_json = {
        seed: find_seed_files(dpaths_split, seed, spec)
        for seed, dpaths_split in dpaths_tag.items()
    }
    print(f"Seeds: {list(fpaths_json)}")
    fitted_models = {
        seed: {
            condition: load_fitted_model(
                fpath, spec.condition_setups[condition], time_scale=spec.time_scale
            )
            for condition, fpath in fpaths.items()
        }
        for seed, fpaths in fpaths_json.items()
    }
    # "all": mean of the per-biomarker metrics (also for older pooled results)
    df_fit = average_over_biomarkers(
        pd.read_csv(dpath_figures / FNAME_FIT, sep="\t")
    ).query("col_biomarker == 'all'")
    df_subject = pd.concat(
        [
            fitted_model.df_subject.assign(condition=condition)
            for condition, fitted_model in fitted_models[seed_time_shifts].items()
        ],
        ignore_index=True,
    )

    # figure
    sns.set_theme(context=CONTEXT, style="ticks", font_scale=FONT_SCALE)
    cols_biomarker = next(iter(fitted_models.values()))[
        spec.condition_centralized
    ].cols_biomarker
    trajectories = prepare_group_trajectories(
        fitted_models,
        spec,
        biomarker_labels={col: get_biomarker_label(col) for col in cols_biomarker},
        xlim_percentile=xlim_percentile,
    )
    models = get_models(spec)
    palette = dict(zip(models, get_categorical_palette(list(models)).values()))
    one_row = len(models) <= MAX_CONDITIONS_ONE_ROW
    height_top = get_trajectory_grid_shape(len(trajectories.panels))[0] * (
        TRAJECTORY_ROW_HEIGHT
    )
    heights = [height_top] + (
        [BOTTOM_HEIGHT] if one_row else [FIT_ROW_HEIGHT, TIME_SHIFTS_ROW_HEIGHT]
    )
    fig = plt.figure(figsize=(FIG_WIDTH, sum(heights)), layout="constrained")
    subfigs = fig.subfigures(len(heights), 1, height_ratios=heights)
    draw_trajectory_grid(
        subfigs[0],
        trajectories,
        format_title=lambda title: wrap_label(title, WIDTH_TITLE),
    )

    n_fit = len(FIT_METRICS)
    if one_row:
        axes_bottom = subfigs[1].subplots(
            1, n_fit + 1, gridspec_kw={"width_ratios": [2.2] * n_fit + [5]}
        )
        axes_fit, ax_time_shifts = axes_bottom[:n_fit], axes_bottom[-1]
    else:
        axes_fit = subfigs[1].subplots(1, n_fit)
        ax_time_shifts = subfigs[2].subplots()
        axes_bottom = [*axes_fit, ax_time_shifts]
    set_names = _plot_fit(
        axes_fit,
        df_fit,
        palette,
        models=models,
        forecast_after=forecast_after,
    )
    (group_handles, group_labels), _ = draw_time_shifts(
        ax_time_shifts,
        df_subject,
        {
            condition: wrap_label(label, WIDTH_TICK_LABEL)
            for condition, label in spec.condition_labels.items()
        },
        light_set=TIME_SHIFTS_LIGHT_SET,
        title=TIME_SHIFTS_TITLE,
    )
    _annotate_correlations(ax_time_shifts, df_subject, spec)
    legend = ax_time_shifts.legend(
        group_handles,
        group_labels,
        loc="center left",
        bbox_to_anchor=(1, 0.5),
        fontsize="small",
        handlelength=1,
        handletextpad=0.4,
        labelspacing=0.3,
        frameon=False,
    )
    _thin_legend_patches(legend)
    for ax in axes_bottom:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=N_YTICKS))
        ax.title.set_fontsize("medium")

    add_models_legend(subfigs[-1], models, palette, set_names)
    sns.despine(fig)

    save_fig_formats(fig, fpath_out, bbox_inches=None)
    plt.close(fig)


@click.command(context_settings=CLICK_CONTEXT_SETTINGS)
@click.option(
    "--results-dir",
    "dpath_results",
    type=click.Path(path_type=Path, file_okay=False, exists=True),
    default=DEFAULT_DPATH_RESULTS_ADNI,
    show_default=True,
    help="Dated results directory of the ADNI multi-seed run.",
)
@click.option(
    "--output-dir",
    "dpath_out",
    type=click.Path(path_type=Path, file_okay=False),
    default=None,
    help="Output directory. Default: <results-dir>/figures.",
)
@click.option(
    "--seed-time-shifts",
    type=int,
    default=DEFAULT_SEED_TIME_SHIFTS,
    show_default=True,
    help="Seed whose estimated time shifts are shown.",
)
@click.option(
    "--xlim-percentile",
    type=click.FloatRange(0, 100, min_open=True),
    default=100,
    show_default=True,
    help="Trajectory x-axis ends at this percentile of the centralized models' "
    "shifted visit times.",
)
@click.option("--overwrite", is_flag=True, help="Overwrite an existing figure.")
@click.option(
    "--condition",
    "conditions",
    type=click.Choice(list(ADNI_CONDITION_LABELS)),
    multiple=True,
    help="Federated condition to show (repeatable). Default: all.",
)
@click.option(
    "--forecast-after",
    type=click.IntRange(min=1),
    default=None,
    help="Plot test scores of forecasts after the first K visits. "
    "Default: the largest K in the results.",
)
def main(**params):
    plot_adni_results_figure(**params)


if __name__ == "__main__":
    main()
