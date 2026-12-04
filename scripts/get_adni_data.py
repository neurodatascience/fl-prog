#!/usr/bin/env python

import enum
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import click
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from fl_prog.freesurfer import COL_SUBJECT, COL_TIMEPOINT, get_df_idp
from fl_prog.utils.constants import CLICK_CONTEXT_SETTINGS, COL_ADAPTATION
from fl_prog.utils.io import DEFAULT_DPATH_DATA, get_dpath_latest, load_json, save_json


class NonIIDStrategy(enum.Enum):
    SITE = "site"
    DIAGNOSIS = "diagnosis"


DEFAULT_N_SITES = 5
DEFAULT_IID = True
DEFAULT_NON_IID_STRATEGY = NonIIDStrategy.SITE

COL_SUBJECT_ADNIMERGE = "RID"
COL_SESSION_ADNIMERGE = "VISCODE"
COL_SITE_ADNIMERGE = "SITE"
COL_GROUP_ADNIMERGE = "DX_bl"
COL_MONTHS_ADNIMERGE = "M"

COL_GROUP = "group"


def _normalize_adni_rid(value) -> str:
    """Normalize ADNI RID values so CSV/string/int representations match."""
    if pd.isna(value):
        return value

    value = str(value).strip()
    value = value.removesuffix(".0")

    return value


def _get_fname_out(tag, i: int | None = None, suffix: str = ".tsv") -> str:
    if i is not None:
        tag = f"{tag}-{i}"
    return f"{tag}{suffix}"


def _split_participants_into_sites(
    participant_ids: list,
    n_sites: int,
    site_map: dict | None = None,
    random_state: int | None = None,
) -> list[np.ndarray]:
    if site_map is None:
        # participant IDs are already shuffled: no need to shuffle groups
        site_map = {
            participant_id: i for i, participant_id in enumerate(participant_ids)
        }
        splitter = GroupKFold(n_splits=n_sites)
    elif random_state is not None:
        # randomize which groups (e.g. ADNI sites) end up in the same node
        splitter = GroupKFold(n_splits=n_sites, shuffle=True, random_state=random_state)
    else:
        splitter = GroupKFold(n_splits=n_sites)

    participant_ids = np.array(participant_ids)

    participant_ids_split = []
    for _, idx_test in splitter.split(
        participant_ids,
        groups=[site_map[participant_id] for participant_id in participant_ids],
    ):
        participant_ids_split.append(participant_ids[idx_test])

    return participant_ids_split


def _add_adnimerge_measures(
    df_idp: pd.DataFrame,
    df_adnimerge: pd.DataFrame,
    measures_adnimerge: Iterable[str],
) -> pd.DataFrame:
    original_index_names = df_idp.index.names
    df_idp.index.names = [COL_SUBJECT_ADNIMERGE, COL_SESSION_ADNIMERGE]

    df_adnimerge_subset = df_adnimerge.set_index(
        [COL_SUBJECT_ADNIMERGE, COL_SESSION_ADNIMERGE]
    )[list(measures_adnimerge)]

    df_merged = df_idp.merge(
        df_adnimerge_subset,
        left_index=True,
        right_index=True,
        validate="1:1",
    )
    df_merged.index.names = original_index_names
    return df_merged


def _get_earliest_values(
    df: pd.DataFrame, col_subject: str, col_time: str, cols: list[str], label: str
) -> pd.DataFrame:
    """Return the earliest non-missing value of each column in ``cols`` per subject.

    The result is indexed by normalized subject ID. Raises an error if a column is
    missing from ``df``; ``label`` names the source file in that error.
    """
    missing_cols = sorted(set(cols) - set(df.columns))
    if missing_cols:
        raise ValueError(f"{label} is missing covariate columns: {missing_cols}")
    df = df.sort_values(col_time)
    subjects = df[col_subject].map(_normalize_adni_rid)
    return df[cols].groupby(subjects).first()


def _add_covariate_columns(
    df_idp: pd.DataFrame,
    covariates: dict[str, dict[str, Any]],
    df_idp_source: pd.DataFrame,
    df_adnimerge: pd.DataFrame | None,
    col_subject_original: str,
) -> pd.DataFrame:
    """Add one column per entry of ``covariates`` to ``df_idp``.

    ``covariates`` maps each output column name to a spec like
    ``{"source": "adnimerge", "column": "PTGENDER", "map": {"Female": 0, "Male": 1}}``.
    ``source`` is ``"idp"`` (read from ``df_idp_source``) or ``"adnimerge"``, and
    ``map`` is optional. Each subject gets the value from their earliest visit where
    it is not missing.
    """
    cols_by_source = {"idp": [], "adnimerge": []}
    for col_out, spec in covariates.items():
        if spec["source"] not in cols_by_source:
            raise ValueError(f"Invalid source for covariate {col_out}: {spec}")
        cols_by_source[spec["source"]].append(spec["column"])

    earliest_by_source = {}
    if cols_by_source["idp"]:
        earliest_by_source["idp"] = _get_earliest_values(
            df_idp_source.reset_index(),
            col_subject_original,
            COL_TIMEPOINT,
            cols_by_source["idp"],
            "IDP file",
        )
    if cols_by_source["adnimerge"]:
        if df_adnimerge is None:
            raise ValueError("ADNIMERGE covariates require --adni-merge")
        earliest_by_source["adnimerge"] = _get_earliest_values(
            df_adnimerge,
            COL_SUBJECT_ADNIMERGE,
            COL_MONTHS_ADNIMERGE,
            cols_by_source["adnimerge"],
            "ADNIMERGE",
        )

    subjects = df_idp.index.get_level_values(col_subject_original).map(
        _normalize_adni_rid
    )
    for col_out, spec in covariates.items():
        col_source = spec["column"]
        values = earliest_by_source[spec["source"]][col_source].dropna()
        if "map" in spec:
            unmapped = set(values) - set(spec["map"])
            if unmapped:
                raise ValueError(f"No mapping for {col_source} values {unmapped}")
            values = values.map(spec["map"])
        df_idp[col_out] = subjects.map(values).astype(float)

        n_missing = int(df_idp[col_out].isna().sum())
        if n_missing:
            print(f"Warning: {n_missing} rows have missing {col_out}.")

    return df_idp


def _build_params_from_simulation(
    simulation_metadata: dict[str, Any],
    cols_biomarker: list[str],
    subjects_by_node: dict[str, list[str]],
) -> dict[str, Any]:
    """Build a ground-truth parameter set from the simulation metadata."""
    params = simulation_metadata["params"]

    if sorted(cols_biomarker) != sorted(simulation_metadata["measures"]):
        raise ValueError(
            "cols_biomarker must match the simulated measures when "
            "--simulation-metadata is provided. Got "
            f"{sorted(cols_biomarker)}, expected "
            f"{sorted(simulation_metadata['measures'])}."
        )

    shift_by_rid = {
        _normalize_adni_rid(rid): float(shift)
        for rid, shift in params["time_shifts"].items()
    }
    acceleration_by_rid = {
        _normalize_adni_rid(rid): float(acceleration)
        for rid, acceleration in params["acceleration_factors"].items()
    }

    time_shifts = []
    acceleration_factors = []
    for participant_ids in subjects_by_node.values():
        normalized_rids = [_normalize_adni_rid(rid) for rid in participant_ids]
        missing_rids = sorted(set(normalized_rids) - set(shift_by_rid))
        if missing_rids:
            raise ValueError(
                "Simulation metadata is missing time shifts for RIDs: "
                f"{missing_rids[:10]}"
            )
        time_shifts.append([shift_by_rid[rid] for rid in normalized_rids])
        acceleration_factors.append(
            [acceleration_by_rid[rid] for rid in normalized_rids]
        )

    return {
        "time_shifts": time_shifts,
        "acceleration_factors": acceleration_factors,
        "k_values": params["k_values"],
        "x0_values": params["x0_values"],
        "scaling_factors": params["scaling_factors"],
        "sigmas": params["sigmas"],
    }


def get_adni_data(
    tag: str,
    fpath_idps: Path,
    n_sites: int,
    dpath_data: Path,
    fpath_config: Path,
    fpath_adni_merge: Path | None = None,
    iid: bool = DEFAULT_IID,
    rng_seed: int | None = None,
    non_iid_strategy: str = DEFAULT_NON_IID_STRATEGY,
    simulation_metadata: Path | None = None,
):
    dpath_out = get_dpath_latest(dpath_data, use_today=True) / tag
    dpath_out.mkdir(parents=True, exist_ok=True)

    config = load_json(fpath_config)

    if simulation_metadata is not None:
        sim_metadata = load_json(simulation_metadata)
    else:
        sim_metadata = None

    json_data = {"settings": locals().copy()}

    rng = np.random.default_rng(rng_seed)

    merge_hemispheres: bool = config.get("merge_hemispheres", False)
    col_subject_original: str = config["col_subject_original"]
    col_session_original: str = config["col_session_original"]
    session_timepoint_map: dict[str, float] = {
        k: float(v) for k, v in config["session_timepoint_map"].items()
    }
    measures: list[str] = config["measures"]
    measures_adnimerge: list[str] = config.get("measures_adnimerge", [])
    max_time: float = config.get("max_time", None)
    covariates: dict[str, dict[str, Any]] = config.get("covariates", {})

    if fpath_adni_merge is not None:
        df_adnimerge = pd.read_csv(
            fpath_adni_merge,
            dtype={
                COL_SUBJECT_ADNIMERGE: str,
                COL_SESSION_ADNIMERGE: str,
                COL_SITE_ADNIMERGE: str,
            },
            low_memory=False,
        )
        df_adnimerge[COL_SESSION_ADNIMERGE] = df_adnimerge[
            COL_SESSION_ADNIMERGE
        ].str.upper()
    else:
        df_adnimerge = None

    try:
        df_idp = get_df_idp(
            fpath_idps,
            merge_hemispheres,
            col_subject_original,
            col_session_original,
            session_timepoint_map,
            measures + [COL_ADAPTATION],
        )
    except KeyError:
        df_idp = get_df_idp(
            fpath_idps,
            merge_hemispheres,
            col_subject_original,
            col_session_original,
            session_timepoint_map,
            measures,
        )
    if measures_adnimerge:
        if df_adnimerge is None:
            raise ValueError(
                "fpath_adni_merge must be provided if requesting ADNIMERGE measures"
            )
        df_idp = _add_adnimerge_measures(
            df_idp,
            df_adnimerge,
            measures_adnimerge + [COL_GROUP_ADNIMERGE],
        )
        df_idp = df_idp.rename(columns={COL_GROUP_ADNIMERGE: COL_GROUP})
    if covariates:
        # Reread the IDP file: df_idp only has the measure columns.
        df_idp_source = get_df_idp(
            fpath_idps,
            False,
            col_subject_original,
            col_session_original,
            session_timepoint_map,
        )
        df_idp = _add_covariate_columns(
            df_idp,
            covariates,
            df_idp_source,
            df_adnimerge,
            col_subject_original,
        )

    if not iid:
        if df_adnimerge is None:
            raise ValueError(
                "fpath_adni_merge must be provided if requesting non-IID split"
            )

        match non_iid_strategy:
            case NonIIDStrategy.SITE:
                site_map = (
                    df_adnimerge.drop_duplicates(
                        [COL_SUBJECT_ADNIMERGE, COL_SITE_ADNIMERGE]
                    )
                    .set_index(COL_SUBJECT_ADNIMERGE)[COL_SITE_ADNIMERGE]
                    .to_dict()
                )
            case NonIIDStrategy.DIAGNOSIS:
                site_map = (
                    df_adnimerge.drop_duplicates([COL_SUBJECT_ADNIMERGE, "DX_bl"])
                    .set_index(COL_SUBJECT_ADNIMERGE)["DX_bl"]
                    .to_dict()
                )
            case _:
                raise ValueError(f"Invalid non_iid_strategy: {non_iid_strategy}")
    else:
        site_map = None

    cols_covariate = sorted(covariates)
    cols_biomarkers = list(
        set(df_idp.columns)
        - {COL_SUBJECT, COL_TIMEPOINT, COL_GROUP, COL_ADAPTATION}
        - set(cols_covariate)
    )
    df_idp = df_idp.dropna(axis="index", subset=cols_biomarkers, how="all")

    if max_time is not None:
        df_idp = df_idp.query(f"{COL_TIMEPOINT} <= {max_time}")
        df_idp.loc[:, COL_TIMEPOINT] = df_idp[COL_TIMEPOINT].astype(float)
        df_idp.loc[:, COL_TIMEPOINT] = df_idp[COL_TIMEPOINT] / max_time

    participant_ids = sorted(
        df_idp.index.get_level_values(col_subject_original).unique().tolist()
    )
    rng.shuffle(participant_ids)

    node_id_map = {}
    subjects_by_node = {}
    scaling_references = {}
    for i_site, site_participant_ids in enumerate(
        _split_participants_into_sites(
            participant_ids, n_sites, site_map=site_map, random_state=rng_seed
        ),
        start=1,
    ):
        node_id = str(i_site)
        subjects_by_node[node_id] = site_participant_ids.tolist()
        df_site = df_idp.loc[site_participant_ids]

        # reindex
        df_site[COL_SUBJECT] = df_site.index.get_level_values(col_subject_original).map(
            lambda x, node_id=node_id: subjects_by_node[node_id].index(x)
        )

        fname_tsv = _get_fname_out(tag, i=i_site)
        fpath_tsv = dpath_out / fname_tsv
        df_site.to_csv(fpath_tsv, sep="\t", index=True)
        print(
            f"Site {i_site}: {df_site.shape}, {len(site_participant_ids)} participants, {fpath_tsv}"
        )
        node_id_map[fname_tsv] = node_id
        scaling_references[fname_tsv] = fname_tsv

    json_data["node_id_map"] = node_id_map

    json_data["cols"] = {
        "col_subject": col_subject_original,
        "col_subject_index": COL_SUBJECT,
        "col_timepoint": COL_TIMEPOINT,
        "cols_biomarker": sorted(
            cols_biomarkers,
        ),
        "col_group": COL_GROUP,
        "cols_covariate": cols_covariate,
    }

    json_data["subjects_by_node"] = subjects_by_node
    json_data["need_scaling"] = True
    json_data["scaling_references"] = scaling_references

    if sim_metadata is not None:
        json_data["params"] = _build_params_from_simulation(
            simulation_metadata=sim_metadata,
            cols_biomarker=sorted(cols_biomarkers),
            subjects_by_node=subjects_by_node,
        )

    fpath_json = dpath_out / _get_fname_out(tag, suffix=".json")
    save_json(fpath_json, json_data)
    print(f"Saved settings, col names, and node ID map to {fpath_json}")


@click.command(context_settings=CLICK_CONTEXT_SETTINGS)
@click.option("--tag", type=str, required=True)
@click.option(
    "--idps",
    "fpath_idps",
    type=click.Path(path_type=Path, file_okay=True, dir_okay=False),
    required=True,
    envvar="ADNI_IDP_FILE",
)
@click.option("--n-sites", "-n", type=int, default=DEFAULT_N_SITES)
@click.option("--iid/--non-iid", default=DEFAULT_IID)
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
    envvar="ADNI_CONFIG_FILE",
)
@click.option(
    "--adni-merge",
    "fpath_adni_merge",
    type=click.Path(path_type=Path, file_okay=True, dir_okay=False),
    envvar="ADNI_MERGE_FILE",
)
@click.option("--rng-seed", type=int, default=None, envvar="RNG_SEED")
@click.option(
    "--non-iid-strategy",
    type=click.Choice(NonIIDStrategy, case_sensitive=False),
    default=DEFAULT_NON_IID_STRATEGY,
)
@click.option(
    "--simulation-metadata",
    type=click.Path(path_type=Path, file_okay=True, dir_okay=False),
    default=None,
    help="Path to the metadata JSON file. Specify when simulated ADNI data is used.",
)
def main(*args, **kwargs):
    get_adni_data(*args, **kwargs)


if __name__ == "__main__":
    main()
