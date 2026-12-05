#!/usr/bin/env python
import copy
from pathlib import Path

import click
import pandas as pd

from fl_prog.covariates import (
    COL_AGE_AT_VISIT,
    METHODS_WITH_FIT,
    add_age_at_visit,
    apply_step,
    fit_step,
)
from fl_prog.utils.constants import CLICK_CONTEXT_SETTINGS
from fl_prog.utils.io import (
    DEFAULT_DPATH_DATA,
    get_dpath_latest,
    load_json,
    save_json,
)

COL_AGE = "AGE"


def _check_no_leakage(
    dfs: dict[str, pd.DataFrame],
    references: dict[str, str],
    fnames_not_merged: list[str],
    col_subject: str,
):
    """Raise an error if a held-out file shares subjects with its fit reference."""
    for fname in fnames_not_merged:
        fname_reference = references[fname]
        if fname_reference == fname:
            continue
        overlap = set(dfs[fname][col_subject]) & set(dfs[fname_reference][col_subject])
        if overlap:
            raise RuntimeError(
                f"{len(overlap)} subjects of {fname} are also in its reference "
                f"{fname_reference}"
            )


def _get_required_columns(steps: list[dict]) -> set[str]:
    """Return the data columns that ``steps`` read, other than the biomarkers."""
    cols = set()
    for step in steps:
        cols.update(step.get("covariates", []))
        if "covariate" in step:
            cols.add(step["covariate"])
    if COL_AGE_AT_VISIT in cols:
        cols = (cols - {COL_AGE_AT_VISIT}) | {COL_AGE}
    return cols


def adjust_covariates(tag: str, dpath_data: Path, fpath_config: Path):
    """Adjust the biomarkers of ``tag`` for covariates and save them under a new tag.

    Steps that need a fit are fitted on each file's scaling reference and applied to
    the file.
    """
    config = load_json(fpath_config)
    tag_new = f"{tag}{config['suffix']}"
    steps = config["steps"]

    dpath_old = get_dpath_latest(dpath_data) / tag
    json_data = load_json(dpath_old / f"{tag}.json")
    if not json_data["need_scaling"]:
        raise RuntimeError("Data has already been scaled. Adjust covariates before.")

    cols = json_data["cols"]
    col_subject = cols["col_subject"]
    measures = cols["cols_biomarker"]
    references: dict[str, str] = json_data["scaling_references"]
    if None in references.values():
        raise RuntimeError("Some files have no reference. Run merge_data.py first.")

    fnames = sorted(set(references) | set(references.values()))
    dfs = {
        fname: pd.read_csv(dpath_old / fname, sep="\t", dtype={col_subject: str})
        for fname in fnames
    }
    _check_no_leakage(dfs, references, json_data["do_not_merge"], col_subject)
    for fname, df in dfs.items():
        missing_cols = _get_required_columns(steps) - set(df.columns)
        if missing_cols:
            raise RuntimeError(
                f"{fname} has no column {sorted(missing_cols)}. Add them to the "
                "covariates of the get_adni_data.py config and rerun it."
            )

    use_age_at_visit = any(
        COL_AGE_AT_VISIT in step.get("covariates", []) for step in steps
    )
    if use_age_at_visit:
        # time is in months divided by max_time, or in months if there is no max_time
        max_time = json_data["settings"]["config"].get("max_time") or 1
        for df in dfs.values():
            add_age_at_visit(df, COL_AGE, cols["col_timepoint"], max_time)

    # Steps are chained: each fit uses the reference as adjusted by earlier steps.
    params_by_step = []
    for step in steps:
        if step["method"] in METHODS_WITH_FIT:
            params_by_reference = {
                fname_reference: fit_step(
                    dfs[fname_reference], step, measures, cols["col_group"]
                )
                for fname_reference in sorted(set(references.values()))
            }
        else:
            params_by_reference = {}
        dfs = {
            fname: apply_step(
                df, step, measures, params_by_reference.get(references.get(fname), {})
            )
            for fname, df in dfs.items()
        }
        params_by_step.append(params_by_reference)

    def _rename(fname: str) -> str:
        return fname.replace(tag, tag_new, 1)

    dpath_new = get_dpath_latest(dpath_data, use_today=True) / tag_new
    dpath_new.mkdir(parents=True, exist_ok=True)
    for fname, df in dfs.items():
        if use_age_at_visit:
            df = df.drop(columns=COL_AGE_AT_VISIT)
        fpath_new = dpath_new / _rename(fname)
        df.to_csv(fpath_new, sep="\t", index=False)
        print(f"Adjusted {fname} -> {fpath_new}")

    json_new = copy.deepcopy(json_data)
    json_new["settings"]["tag"] = tag_new
    json_new["node_id_map"] = {
        _rename(fname): node_id for fname, node_id in json_data["node_id_map"].items()
    }
    json_new["scaling_references"] = {
        _rename(fname): _rename(fname_reference)
        for fname, fname_reference in references.items()
    }
    json_new["do_not_merge"] = [_rename(fname) for fname in json_data["do_not_merge"]]
    json_new["covariate_adjustment"] = {
        "source_tag": tag,
        "config": config,
        "params_by_step": [
            {_rename(fname): params for fname, params in params_by_reference.items()}
            for params_by_reference in params_by_step
        ],
    }
    fpath_json_new = dpath_new / f"{tag_new}.json"
    save_json(fpath_json_new, json_new)
    print(f"Saved new JSON data to {fpath_json_new}")
    print(f"Use new tag --tag {tag_new} in next steps")


@click.command(context_settings=CLICK_CONTEXT_SETTINGS)
@click.option("--tag", type=str, required=True)
@click.option(
    "--data-dir",
    "dpath_data",
    type=click.Path(path_type=Path, file_okay=False, dir_okay=True),
    default=DEFAULT_DPATH_DATA,
)
@click.option(
    "--config",
    "fpath_config",
    type=click.Path(path_type=Path, file_okay=True, dir_okay=False),
    required=True,
    help="JSON file with the tag suffix and the list of adjustment steps.",
)
def main(tag: str, dpath_data: Path, fpath_config: Path):
    """Adjust ADNI biomarkers for covariates like age, sex and ICV."""
    adjust_covariates(tag, dpath_data, fpath_config)


if __name__ == "__main__":
    main()
