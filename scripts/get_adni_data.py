#!/usr/bin/env python

import enum
from collections.abc import Iterable, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple

import click
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold

from fl_prog.freesurfer import COL_SUBJECT, COL_TIMEPOINT, get_df_idp
from fl_prog.utils.constants import CLICK_CONTEXT_SETTINGS, COL_ADAPTATION
from fl_prog.utils.io import DEFAULT_DPATH_DATA, get_dpath_latest, load_json, save_json


class NonIIDStrategy(enum.Enum):
    SITE = "site"
    DIAGNOSIS = "diagnosis"


# --site spec for a site with every diagnosis group
SITE_SPEC_ALL = "all"


class SiteSpec(NamedTuple):
    groups: list[str] | None  # None: every group
    fraction: float | None  # share of each group taken first, if set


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
    participant_ids: list, n_sites: int
) -> list[np.ndarray]:
    """Split ``participant_ids`` into ``n_sites`` groups of near-equal size."""
    participant_ids = np.array(participant_ids)
    # participant IDs are already shuffled: each one is its own group
    splitter = GroupKFold(n_splits=n_sites)
    return [
        participant_ids[idx_test]
        for _, idx_test in splitter.split(
            participant_ids, groups=np.arange(len(participant_ids))
        )
    ]


def _get_site_scores(
    df_idp: pd.DataFrame,
    cols_biomarker: list[str],
    site_map: dict,
    col_subject_original: str,
    rng: np.random.Generator,
) -> pd.Series:
    """Score each original site by its mean early values of ``cols_biomarker``.

    Each subject contributes the earliest non-missing value of each column,
    z-scored across all subjects. Each site's means are computed from a bootstrap
    sample of its subjects (drawn with ``rng``), then projected onto their first
    principal component. Returns the scores indexed by original site.
    """
    df_first = (
        df_idp.sort_values(COL_TIMEPOINT)
        .groupby(level=col_subject_original)[cols_biomarker]
        .first()
    )
    # site differences are measured relative to the spread between subjects
    df_first = (df_first - df_first.mean()) / df_first.std()
    sites = df_first.index.map(site_map)
    means = {}
    for site, df_site in df_first.groupby(sites):
        idx = rng.choice(len(df_site), size=len(df_site), replace=True)
        means[site] = df_site.iloc[idx].mean(axis="index", skipna=True)
    # a site with no values for a column gets the overall mean
    df_means = pd.DataFrame(means).T.fillna(0)

    values = df_means.to_numpy()
    if values.shape[1] == 1:
        scores = values[:, 0]
    else:
        pca = PCA(n_components=1).fit(values)
        scores = pca.transform(values)[:, 0]
        # the sign of a principal component is arbitrary
        if pca.components_[0].sum() < 0:
            scores = -scores
    return pd.Series(scores, index=df_means.index)


def _split_sites_by_similarity(
    participant_ids: list,
    site_map: dict,
    site_scores: pd.Series,
    n_sites: int,
) -> list[np.ndarray]:
    """Group original sites with similar ``site_scores`` into ``n_sites`` nodes.

    Sites are sorted by score and cut into contiguous chunks with about the same
    number of subjects. Returns the participant IDs of each node in input order,
    from the lowest to the highest scores.
    """
    participant_ids = np.array(participant_ids)
    sites = np.array([site_map[pid] for pid in participant_ids])
    counts = pd.Series(sites).value_counts().reindex(site_scores.sort_values().index)
    n_before = counts.cumsum() - counts
    # assign each site by the midpoint of its subjects
    chunks = np.floor(n_sites * (n_before + counts / 2) / counts.sum()).astype(int)
    if set(chunks) != set(range(n_sites)):
        raise ValueError(
            f"Cannot group {len(counts)} original sites into {n_sites} nodes"
        )

    participant_ids_split = []
    for i_chunk in range(n_sites):
        sites_chunk = chunks.index[chunks == i_chunk]
        scores_chunk = site_scores[sites_chunk]
        print(
            f"Node {i_chunk + 1}: {len(sites_chunk)} original sites, "
            f"{counts[sites_chunk].sum()} subjects, "
            f"scores {scores_chunk.min():.2f} to {scores_chunk.max():.2f}"
        )
        participant_ids_split.append(participant_ids[np.isin(sites, sites_chunk)])
    return participant_ids_split


def _parse_site_spec(spec: str) -> SiteSpec:
    """Parse a --site spec: ``GROUP[+GROUP...][@FRAC]`` or ``all[@FRAC]``."""
    groups_str, sep, fraction_str = spec.partition("@")
    fraction = None
    if sep:
        try:
            fraction = float(Fraction(fraction_str.strip()))
        except ValueError as exception:
            raise ValueError(
                f"Invalid fraction {fraction_str!r} in site spec {spec!r}"
            ) from exception
        if not 0 < fraction < 1:
            raise ValueError(f"Fraction in site spec {spec!r} must be in (0, 1)")
    groups_str = groups_str.strip()
    if groups_str == SITE_SPEC_ALL:
        return SiteSpec(groups=None, fraction=fraction)
    groups = [group.strip() for group in groups_str.split("+")]
    if not all(groups) or len(set(groups)) != len(groups):
        raise ValueError(f"Invalid groups in site spec {spec!r}")
    return SiteSpec(groups=groups, fraction=fraction)


def _split_participants_by_groups(
    participant_ids: Sequence[str],
    group_map: dict[str, str],
    adaptation_map: dict[str, bool],
    site_specs: Sequence[SiteSpec],
) -> list[np.ndarray]:
    """Split shuffled ``participant_ids`` into sites by diagnosis group.

    With no ``site_specs``, each group gets its own site, in sorted group order.
    Within each group, a site with a fraction takes that share of the group first.
    The rest of the group is split evenly among the other sites with that group.
    Both steps are done separately for adaptation and other subjects, so that
    adaptation subjects are spread evenly too.

    Returns the participant IDs of each site, in input order.
    """
    participant_ids = np.asarray(participant_ids)
    groups = np.array([group_map[pid] for pid in participant_ids])
    is_adaptation = np.array(
        [adaptation_map.get(pid, False) for pid in participant_ids]
    )
    all_groups = sorted(set(groups))
    if not site_specs:
        site_specs = [SiteSpec(groups=[group], fraction=None) for group in all_groups]

    groups_per_site = [
        all_groups if spec.groups is None else spec.groups for spec in site_specs
    ]
    unknown_groups = {g for gs in groups_per_site for g in gs} - set(all_groups)
    if unknown_groups:
        raise ValueError(
            f"Unknown groups in site specs: {sorted(unknown_groups)}. "
            f"Available: {all_groups}"
        )

    sites = np.full(len(participant_ids), -1, dtype=int)
    for group in all_groups:
        sites_with_fraction = [
            i
            for i, spec in enumerate(site_specs)
            if group in groups_per_site[i] and spec.fraction is not None
        ]
        sites_even = [
            i
            for i, spec in enumerate(site_specs)
            if group in groups_per_site[i] and spec.fraction is None
        ]
        for adaptation in (True, False):
            idx = np.flatnonzero((groups == group) & (is_adaptation == adaptation))
            for i_site in sites_with_fraction:
                n_taken = round(site_specs[i_site].fraction * len(idx))
                sites[idx[:n_taken]] = i_site
                idx = idx[n_taken:]
            if len(idx) == 0:
                continue
            if not sites_even:
                raise ValueError(
                    f"{len(idx)} subjects in group {group!r} have no site: add a site "
                    "with this group and no fraction"
                )
            for i_site, idx_site in zip(
                sites_even, np.array_split(idx, len(sites_even))
            ):
                sites[idx_site] = i_site

    return [participant_ids[sites == i_site] for i_site in range(len(site_specs))]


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
    sites: Iterable[str] = (),
    cross_sectional_nodes: Iterable[str] = (),
    simulation_metadata: Path | None = None,
):
    sites = list(sites)
    cross_sectional_nodes = list(cross_sectional_nodes)
    use_groups = not iid and non_iid_strategy == NonIIDStrategy.DIAGNOSIS
    if sites and not use_groups:
        raise ValueError("--site is only used with --non-iid-strategy diagnosis")
    site_specs = [_parse_site_spec(spec) for spec in sites]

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
                    df_adnimerge.drop_duplicates(
                        [COL_SUBJECT_ADNIMERGE, COL_GROUP_ADNIMERGE]
                    )
                    .set_index(COL_SUBJECT_ADNIMERGE)[COL_GROUP_ADNIMERGE]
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

    if use_groups:
        if COL_ADAPTATION in df_idp.columns:
            adaptation_map = (
                df_idp[COL_ADAPTATION]
                .astype(bool)
                .groupby(level=col_subject_original)
                .any()
                .to_dict()
            )
        else:
            adaptation_map = {}
        participant_ids_by_site = _split_participants_by_groups(
            participant_ids, site_map, adaptation_map, site_specs
        )
    elif site_map is not None:
        # ADNIMERGE clinical scores mostly reflect diagnosis, not site
        cols_mri = sorted(set(cols_biomarkers) - set(measures_adnimerge))
        site_scores = _get_site_scores(
            df_idp, cols_mri, site_map, col_subject_original, rng
        )
        participant_ids_by_site = _split_sites_by_similarity(
            participant_ids, site_map, site_scores, n_sites
        )
    else:
        participant_ids_by_site = _split_participants_into_sites(
            participant_ids, n_sites
        )

    unknown_nodes = sorted(
        set(cross_sectional_nodes)
        - {str(i) for i in range(1, len(participant_ids_by_site) + 1)}
    )
    if unknown_nodes:
        raise ValueError(f"Unknown cross-sectional nodes: {unknown_nodes}")

    node_id_map = {}
    subjects_by_node = {}
    scaling_references = {}
    for i_site, site_participant_ids in enumerate(participant_ids_by_site, start=1):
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
    # training subjects at these nodes keep only their first visit after the split
    json_data["cross_sectional_nodes"] = cross_sectional_nodes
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
    help=(
        "site: group original ADNI sites with similar mean MRI measures."
        " diagnosis: split by baseline diagnosis (see --site)."
    ),
)
@click.option(
    "--site",
    "sites",
    type=str,
    multiple=True,
    help=(
        "One site for --non-iid-strategy diagnosis, repeated once per site. Format:"
        f" GROUP[+GROUP...][@FRAC] or {SITE_SPEC_ALL}[@FRAC], e.g. CN+AD or"
        f" {SITE_SPEC_ALL}@1/5. A site with @FRAC takes that share of each of its"
        " groups. Other subjects of a group are split evenly among the sites without"
        " @FRAC that have the group. Default: one site per group. Overrides"
        " --n-sites."
    ),
)
@click.option(
    "--cross-sectional-node",
    "cross_sectional_nodes",
    type=str,
    multiple=True,
    help=(
        "Node ID (1 to the number of sites) whose training subjects keep only their"
        " first visit. Can be repeated."
    ),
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
