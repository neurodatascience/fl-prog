#!/usr/bin/env python
import json
import shutil
from collections.abc import Iterable
from pathlib import Path

import click
import numpy as np
import pandas as pd
from declearn.optimizer.modules import ScaffoldServerModule
from fedbiomed.common.optimizers.optimizer import Optimizer
from fedbiomed.common.serializer import Serializer
from fedbiomed.researcher.aggregators.fedavg import FedAverage
from fedbiomed.researcher.aggregators.scaffold import Scaffold

from fl_prog.aggregator import MissingBiomarkerFedAverage
from fl_prog.model import LogisticRegressionModelWithShift
from fl_prog.training_plan import FLProgTrainingPlan
from fl_prog.utils.constants import (
    CLICK_CONTEXT_SETTINGS,
    NODE_ID_CENTRALIZED,
    NODE_PREFIX,
    Penalty,
    Setup,
)
from fl_prog.utils.fbm_node import load_node_db
from fl_prog.utils.io import (
    DEFAULT_DPATH_DATA,
    DEFAULT_DPATH_FEDBIOMED,
    DEFAULT_DPATH_RESULTS,
    get_dpath_latest,
    get_missing_biomarkers,
    get_node_id_map,
    load_json,
    save_json,
    working_directory,
)

DEFAULT_SETUPS = (Setup.FEDERATED, Setup.CENTRALIZED)
DEFAULT_N_ROUNDS = 5
DEFAULT_N_UPDATES = 100
DEFAULT_BATCH_SIZE = 100000  # all data (no batching)
DEFAULT_LEARNING_RATE = 0.1
DEFAULT_LAMBDA_TIME_SHIFTS = 0.01
DEFAULT_PENALTY_TIME_SHIFTS = Penalty.L2
DEFAULT_WITH_ACCELERATION = True
DEFAULT_LAMBDA_ACCELERATION_FACTORS = 0.1
DEFAULT_PENALTY_ACCELERATION_FACTORS = Penalty.L2
DEFAULT_LAMBDA_K_VALUES = 0.01
DEFAULT_PENALTY_K_VALUES = Penalty.L2
DEFAULT_WITH_SCALING = False
DEFAULT_AGGREGATOR_NAME = "fedavg"
DEFAULT_FEDPROX_MU = 1.0
DEFAULT_OPTIMIZER_NAME = "adam"

VALID_AGGREGATOR_NAMES = [
    "fedavg",
    "fedprox",  # penalizes all trainable params (including local ones)
    "fedprox_shared",  # only penalizes shared biomarker-level params
    "scaffold_native",  # native (not declearn) Scaffold aggregator, use with --optimizer sgd
    "scaffold_adam",  # declearn Scaffold with Adam
]
VALID_OPTIMIZER_NAMES = ["adam", "sgd"]
PREFIX_DNAME_TENSORBOARD = "tensorboard-"


def _results_exist(fpath_out: Path) -> bool:
    if not fpath_out.exists():
        return False

    json_results = load_json(fpath_out)
    return "results" in json_results


def _check_node_datasets(
    dpath_fbm: Path,
    dpath_data: Path,
    node_id_map: dict[str, str],
    /,
    node_ids: Iterable[str] | None = None,
):
    """Check that datasets are in the nodes."""
    for filename_tsv, node_id in node_id_map.items():
        if node_ids is not None and node_id not in node_ids:
            continue
        dpath_node = dpath_fbm / f"{NODE_PREFIX}{node_id}".replace("_", "-")
        fpath_tsv = (dpath_data / filename_tsv).resolve()
        df_datasets = load_node_db(dpath_node=dpath_node)

        if str(fpath_tsv) not in df_datasets["path"].to_list():
            raise RuntimeError(
                f"Dataset {fpath_tsv} not found in node {dpath_node}. "
                "Please add the dataset to the node before running this script."
            )


def _get_n_participants_map(
    dpath_data: Path, node_id_map: dict, col_subject_id: str
) -> dict[str, int]:
    n_participants_map = {}
    for fpath_tsv, node_id in node_id_map.items():
        df = pd.read_csv(dpath_data / fpath_tsv, sep="\t")
        if col_subject_id not in df.columns:
            raise ValueError(
                f"Subject column '{col_subject_id}' not found in {fpath_tsv}"
            )
        n_participants_map[f"{NODE_PREFIX}{node_id}"] = df[col_subject_id].nunique()
    return n_participants_map


def _get_model_args(
    dpath_data: Path,
    col_subject_id: str,
    col_time: str,
    cols_biomarker: Iterable[str],
    node_id_map: dict[str, str],
    lambda_time_shifts: float = DEFAULT_LAMBDA_TIME_SHIFTS,
    lambda_acceleration_factors: float = DEFAULT_LAMBDA_ACCELERATION_FACTORS,
    lambda_k_values: float = DEFAULT_LAMBDA_K_VALUES,
    with_acceleration: bool = DEFAULT_WITH_ACCELERATION,
    penalty_time_shifts: str = DEFAULT_PENALTY_TIME_SHIFTS,
    penalty_acceleration_factors: str = DEFAULT_PENALTY_ACCELERATION_FACTORS,
    penalty_k_values: Penalty = DEFAULT_PENALTY_K_VALUES,
    with_scaling: bool = DEFAULT_WITH_SCALING,
):
    return {
        "colnames": {
            "col_subject_id": col_subject_id,
            "col_time": col_time,
            "cols_biomarker": cols_biomarker,
        },
        "lr_with_shift": {
            "n_features": len(cols_biomarker),
            "lambda_time_shifts": lambda_time_shifts,
            "penalty_time_shifts": penalty_time_shifts.value,
            "with_acceleration": with_acceleration,
            "lambda_acceleration_factors": lambda_acceleration_factors,
            "penalty_acceleration_factors": penalty_acceleration_factors.value,
            "with_scaling": with_scaling,
            "lambda_k_values": lambda_k_values,
            "penalty_k_values": penalty_k_values.value,
        },
        "node_specific_args": {
            "n_participants": _get_n_participants_map(
                dpath_data, node_id_map, col_subject_id
            )
        },
    }


def _get_training_args(
    n_updates: int = DEFAULT_N_UPDATES,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    aggregator_name: str = DEFAULT_AGGREGATOR_NAME,
    random_seed: int | None = None,
    fedprox_mu: float = DEFAULT_FEDPROX_MU,
    optimizer_name: str = DEFAULT_OPTIMIZER_NAME,
    local_lr_multiplier: float | None = None,
):
    training_args = {
        "num_updates": n_updates,
        "loader_args": {"batch_size": batch_size, "shuffle": False},
        "optimizer_args": {
            "lr": learning_rate,
            "aggregator_name": aggregator_name,
            "optimizer_name": optimizer_name,
        },
    }

    if random_seed is not None:
        training_args["random_seed"] = random_seed

    if local_lr_multiplier is not None:
        training_args["optimizer_args"]["local_lr_multiplier"] = local_lr_multiplier

    if aggregator_name == "fedprox":
        training_args["fedprox_mu"] = fedprox_mu
    elif aggregator_name == "fedprox_shared":
        training_args["optimizer_args"]["fedprox_shared_mu"] = fedprox_mu
    return training_args


def _get_aggregator(
    aggregator_name: str,
    cols_biomarker: Iterable[str],
    missing_biomarkers: dict[str, list[str]],
):
    if aggregator_name == "scaffold_native":
        return Scaffold(server_lr=1)
    if aggregator_name == "scaffold_adam":
        # Scaffold is handled by declearn optimizers
        return FedAverage()
    # FedProx is FedAvg with additional training arg
    return MissingBiomarkerFedAverage(cols_biomarker, missing_biomarkers)


def _get_agg_optimizer(aggregator_name: str):
    if aggregator_name == "scaffold_adam":
        return Optimizer(lr=1.0, modules=[ScaffoldServerModule()])
    return None


def _run_experiment(
    dpath_fbm: Path,
    nodes: Iterable[str],
    tags: Iterable[str],
    model_args: dict,
    training_args: dict,
    n_rounds: int = DEFAULT_N_ROUNDS,
    aggregator_name: str = DEFAULT_AGGREGATOR_NAME,
    missing_biomarkers: dict[str, list[str]] | None = None,
    with_tensorboard: bool = False,
    dpath_tensorboard: Path | None = None,
    save_training_replies: bool = False,
    save_all_aggregated_params: bool = False,
):

    training_args = training_args.copy()

    with working_directory(dpath_fbm):
        from fedbiomed.researcher.federated_workflows import Experiment

        experiment = Experiment(
            nodes=list(nodes),
            tags=tags,
            training_plan_class=FLProgTrainingPlan,
            model_args=model_args,
            round_limit=n_rounds,
            training_args=training_args,
            aggregator=_get_aggregator(
                aggregator_name,
                model_args["colnames"]["cols_biomarker"],
                missing_biomarkers or {},
            ),
            agg_optimizer=_get_agg_optimizer(aggregator_name),
            node_selection_strategy=None,
            tensorboard=with_tensorboard,
        )
        for _ in range(n_rounds):
            if "random_seed" in training_args:
                training_args["random_seed"] += 1
            experiment.set_training_args(training_args)
            experiment.run_once()

    fbm_model: LogisticRegressionModelWithShift = experiment.training_plan().model()
    final_params = experiment.aggregated_params()[experiment.round_limit() - 1][
        "params"
    ]

    # get node-side time shift and acceleration factorvalues
    time_shifts = {}
    acceleration_factors = {}
    for node in nodes:
        node_state_file = experiment._node_state_agent.get_last_node_states()[node]

        fpath_persistent_params = (
            dpath_fbm
            / node.replace("_", "-")
            / "var"
            / f"node_state_{node}"
            / f"experiment_id_{experiment.id}"
            / f"persistent_model_weights_{experiment.round_current() - 1}_{node_state_file}"
        )
        print(f"Loading local params for node {node} from {fpath_persistent_params}")

        final_local_persistent = Serializer.load(fpath_persistent_params)
        time_shifts[node] = final_local_persistent["time_shifts"].data.numpy()

        if "parametrizations.acceleration_factors.original" in final_local_persistent:
            acceleration_factors[node] = fbm_model.get_acceleration_factors(
                final_local_persistent["parametrizations.acceleration_factors.original"]
            ).data.numpy()
        else:
            acceleration_factors[node] = np.ones_like(time_shifts[node])

    if "parametrizations.scaling_factors.original" in final_params:
        scaling_factors = fbm_model.get_scaling_factors(
            final_params["parametrizations.scaling_factors.original"]
        ).data.numpy()
    else:
        scaling_factors = np.ones_like(final_params["x0_values"].data.numpy())

    results = {
        "estimated_k_values": fbm_model.get_k_values(
            final_params["parametrizations.k_values.original"]
        ).data.numpy(),
        "estimated_x0_values": final_params["x0_values"].data.numpy(),
        "estimated_scaling_factors": scaling_factors,
        "estimated_sigma": fbm_model.get_sigma(
            final_params["parametrizations.sigma.original"]
        ).data.numpy(),
        "estimated_time_shifts": time_shifts,
        "estimated_acceleration_factors": acceleration_factors,
    }

    if save_training_replies:
        results["training_replies"] = experiment.training_replies()

    if save_all_aggregated_params:
        results["aggregated_params"] = experiment.aggregated_params()

    # move loss data (overwriting if needed)
    if with_tensorboard:
        dpath_tensorboard.mkdir(exist_ok=True)
        for dpath_node_src in Path(experiment.tensorboard_results_path).glob("*"):
            dpath_node_dest = dpath_tensorboard / dpath_node_src.name
            if dpath_node_dest.exists():
                shutil.rmtree(dpath_node_dest)
            shutil.move(dpath_node_src, dpath_node_dest)

    return results


def run_fedbiomed(
    tag: str,
    dpath_fbm: Path,
    dpath_data: Path,
    dpath_results: Path,
    setups: Iterable[Setup] = DEFAULT_SETUPS,
    node_id_centralized: str = NODE_ID_CENTRALIZED,
    n_rounds: int = DEFAULT_N_ROUNDS,
    n_updates: int = DEFAULT_N_UPDATES,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    lambda_time_shifts: float = DEFAULT_LAMBDA_TIME_SHIFTS,
    penalty_time_shifts: Penalty = DEFAULT_PENALTY_TIME_SHIFTS,
    with_acceleration: bool = DEFAULT_WITH_ACCELERATION,
    lambda_acceleration_factors: float = DEFAULT_LAMBDA_ACCELERATION_FACTORS,
    penalty_acceleration_factors: Penalty = DEFAULT_PENALTY_ACCELERATION_FACTORS,
    with_scaling: bool = DEFAULT_WITH_SCALING,
    lambda_k_values: float = DEFAULT_LAMBDA_K_VALUES,
    penalty_k_values: Penalty = DEFAULT_PENALTY_K_VALUES,
    aggregator_name: str = DEFAULT_AGGREGATOR_NAME,
    fedprox_mu: float = DEFAULT_FEDPROX_MU,
    optimizer_name: str = DEFAULT_OPTIMIZER_NAME,
    local_lr_multiplier: float | None = None,
    with_tensorboard: bool = False,
    save_training_replies: bool = False,
    save_all_aggregated_params: bool = False,
    random_seed: int | None = None,
    overwrite: bool = False,
    print_run_tag: bool = False,
):
    setups = set(setups)

    if aggregator_name == "scaffold_native" and optimizer_name != "sgd":
        raise click.UsageError(
            "Fed-BioMed's native Scaffold only supports SGD, use --optimizer sgd"
        )
    if aggregator_name == "scaffold_adam" and optimizer_name != "adam":
        raise click.UsageError("scaffold_adam only supports Adam, use --optimizer adam")
    if local_lr_multiplier is not None and optimizer_name != "sgd":
        raise click.UsageError(
            "--local-lr-multiplier is only used with --optimizer sgd"
        )

    run_tag = "-".join(
        [
            "fedbiomed",
            "_".join(sorted(Setup(setup).value for setup in setups)),
            f"{n_rounds}",
            f"{n_updates}",
            f"{batch_size}",
            f"lr{learning_rate}",
            f"timeshifts_{penalty_time_shifts.value}_{lambda_time_shifts}",
            (
                f"accel_{penalty_acceleration_factors.value}_{lambda_acceleration_factors}"
                if with_acceleration
                else "no_accel"
            ),
            f"k_{penalty_k_values.value}_{lambda_k_values}",
            "scaling" if with_scaling else "no_scaling",
            (
                f"{aggregator_name}_mu{fedprox_mu}"
                if aggregator_name in ("fedprox", "fedprox_shared")
                else aggregator_name
            )
            # scaffold_adam: optimizer already in the aggregator name
            + (f"_{optimizer_name}" if aggregator_name != "scaffold_adam" else "")
            + (
                f"_locallr{local_lr_multiplier}"
                if local_lr_multiplier is not None
                else ""
            ),
            f"{random_seed}" if random_seed is not None else "no_seed",
        ]
    )
    if print_run_tag:
        # e.g. to select the results file of this run in get_metrics.py --run-tag
        click.echo(run_tag)
        return

    dpath_out = get_dpath_latest(dpath_results, use_today=True) / tag
    fpath_out = dpath_out / f"{run_tag}-estimated_params.json"
    if _results_exist(fpath_out) and not overwrite:
        click.secho(
            f"{fpath_out} already exists. Use --overwrite to overwrite.",
            fg="red",
            bold=True,
        )
        return

    dpath_data = get_dpath_latest(dpath_data) / tag
    fpath_config = dpath_data / f"{tag}.json"
    try:
        config = json.loads(fpath_config.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        raise RuntimeError(f"Expected a JSON file at {fpath_config}")

    node_id_map = get_node_id_map(fpath_config)
    missing_biomarkers = {
        f"{NODE_PREFIX}{node_id}": names
        for node_id, names in get_missing_biomarkers(fpath_config).items()
    }
    if missing_biomarkers and aggregator_name.startswith("scaffold"):
        raise click.UsageError(
            f"{aggregator_name} does not support biomarkers missing at a node: "
            f"{missing_biomarkers}"
        )

    try:
        model_args = _get_model_args(
            dpath_data,
            config["cols"]["col_subject_index"],
            config["cols"]["col_timepoint"],
            config["cols"]["cols_biomarker"],
            node_id_map,
            lambda_time_shifts=lambda_time_shifts,
            lambda_acceleration_factors=lambda_acceleration_factors,
            with_acceleration=with_acceleration,
            penalty_time_shifts=penalty_time_shifts,
            penalty_acceleration_factors=penalty_acceleration_factors,
            with_scaling=with_scaling,
            lambda_k_values=lambda_k_values,
            penalty_k_values=penalty_k_values,
        )
    except KeyError:
        raise RuntimeError(
            f'{fpath_config} should have a "cols" entry with keys: '
            '"col_subject" (str), "col_timepoint" (str), "cols_biomarker" (list[str])'
        )

    # only check nodes used by the requested setup(s)
    node_ids_used = set()
    if Setup.FEDERATED in setups:
        node_ids_used.update(set(node_id_map.values()) - {node_id_centralized})
    if Setup.CENTRALIZED in setups:
        node_ids_used.add(node_id_centralized)
    _check_node_datasets(dpath_fbm, dpath_data, node_id_map, node_ids=node_ids_used)

    training_args = _get_training_args(
        n_updates,
        batch_size,
        learning_rate,
        aggregator_name,
        random_seed,
        fedprox_mu=fedprox_mu,
        optimizer_name=optimizer_name,
        local_lr_multiplier=local_lr_multiplier,
    )

    nodes_federated = sorted(
        [
            f"{NODE_PREFIX}{node_id}"
            for node_id in set(node_id_map.values()) - {node_id_centralized}
        ]
    )

    dpath_tensorboard = None
    if with_tensorboard:
        dpath_tensorboard = dpath_out / f"{PREFIX_DNAME_TENSORBOARD}{run_tag}"

    json_data = {"settings": locals()}

    tags = [tag]

    dpath_out.mkdir(parents=True, exist_ok=True)
    save_json(fpath_out, json_data)

    json_data["results"] = {}

    # federated
    if Setup.FEDERATED in setups:
        results_federated = _run_experiment(
            dpath_fbm,
            nodes=nodes_federated,
            tags=tags,
            model_args=model_args,
            training_args=training_args,
            n_rounds=n_rounds,
            aggregator_name=aggregator_name,
            missing_biomarkers=missing_biomarkers,
            with_tensorboard=with_tensorboard,
            dpath_tensorboard=dpath_tensorboard,
            save_training_replies=save_training_replies,
            save_all_aggregated_params=save_all_aggregated_params,
        )

        json_data["results"]["federated"] = results_federated
        save_json(fpath_out, json_data)

    # centralized
    if Setup.CENTRALIZED in setups:
        results_centralized = _run_experiment(
            dpath_fbm,
            nodes=[f"{NODE_PREFIX}{node_id_centralized}"],
            tags=tags,
            model_args=model_args,
            training_args=training_args,
            n_rounds=n_rounds,
            aggregator_name=aggregator_name,
            missing_biomarkers=missing_biomarkers,
            with_tensorboard=with_tensorboard,
            dpath_tensorboard=dpath_tensorboard,
            save_training_replies=save_training_replies,
            save_all_aggregated_params=save_all_aggregated_params,
        )

        json_data["results"]["centralized"] = results_centralized
        save_json(fpath_out, json_data)

    print(f"Saved results to {fpath_out}")


@click.command(context_settings=CLICK_CONTEXT_SETTINGS)
@click.option("--tag", type=str, required=True)
@click.option(
    "--data-dir",
    "dpath_data",
    type=click.Path(path_type=Path, file_okay=False, dir_okay=True),
    default=DEFAULT_DPATH_DATA,
)
@click.option(
    "--results-dir",
    "dpath_results",
    type=click.Path(path_type=Path, file_okay=False, dir_okay=True),
    default=DEFAULT_DPATH_RESULTS,
)
@click.option(
    "--fedbiomed-dir",
    "dpath_fbm",
    type=click.Path(path_type=Path, exists=True, file_okay=False, dir_okay=True),
    default=DEFAULT_DPATH_FEDBIOMED,
)
@click.option(
    "--setup",
    "setups",
    type=click.Choice(Setup, case_sensitive=False),
    multiple=True,
    default=DEFAULT_SETUPS,
)
@click.option(
    "--node-centralized", "node_id_centralized", type=str, default=NODE_ID_CENTRALIZED
)
@click.option("--n-rounds", type=click.IntRange(min=1), default=DEFAULT_N_ROUNDS)
@click.option("--n-updates", type=click.IntRange(min=1), default=DEFAULT_N_UPDATES)
@click.option("--batch-size", type=click.IntRange(min=1), default=DEFAULT_BATCH_SIZE)
@click.option(
    "--learning-rate",
    type=click.FloatRange(min=0, min_open=True),
    default=DEFAULT_LEARNING_RATE,
)
@click.option(
    "--lambda-time-shifts",
    "lambda_time_shifts",
    type=click.FloatRange(min=0),
    default=DEFAULT_LAMBDA_TIME_SHIFTS,
    help="Regularization strength for time shifts",
)
@click.option(
    "--lambda-acceleration-factors",
    "lambda_acceleration_factors",
    type=click.FloatRange(min=0),
    default=DEFAULT_LAMBDA_ACCELERATION_FACTORS,
    help="Regularization strength for acceleration factors",
)
@click.option(
    "--with-acceleration/--no-acceleration",
    default=DEFAULT_WITH_ACCELERATION,
    help="Whether to include acceleration factors in the model",
)
@click.option(
    "--penalty-time-shifts",
    type=click.Choice(Penalty, case_sensitive=False),
    default=DEFAULT_PENALTY_TIME_SHIFTS,
    help="Penalty type for time shifts",
)
@click.option(
    "--penalty-acceleration-factors",
    type=click.Choice(Penalty, case_sensitive=False),
    default=DEFAULT_PENALTY_ACCELERATION_FACTORS,
    help="Penalty type for acceleration factors",
)
@click.option(
    "--with-scaling/--no-scaling",
    default=DEFAULT_WITH_SCALING,
    help="Whether to include scaling factors in the model",
)
@click.option(
    "--lambda-k-values",
    "lambda_k_values",
    type=click.FloatRange(min=0),
    default=DEFAULT_LAMBDA_K_VALUES,
    help="Regularization strength for (log) k values",
)
@click.option(
    "--penalty-k-values",
    type=click.Choice(Penalty, case_sensitive=False),
    default=DEFAULT_PENALTY_K_VALUES,
    help="Penalty type for (log) k values",
)
@click.option(
    "--aggregator",
    "aggregator_name",
    type=click.Choice(VALID_AGGREGATOR_NAMES),
    default=DEFAULT_AGGREGATOR_NAME,
)
@click.option(
    "--fedprox-mu",
    type=click.FloatRange(min=0, min_open=True),
    default=DEFAULT_FEDPROX_MU,
    help="Proximal term strength (only used with --aggregator fedprox/fedprox_shared)",
)
@click.option(
    "--optimizer",
    "optimizer_name",
    type=click.Choice(VALID_OPTIMIZER_NAMES),
    default=DEFAULT_OPTIMIZER_NAME,
    help="Node-side optimizer",
)
@click.option(
    "--local-lr-multiplier",
    type=click.FloatRange(min=0, min_open=True),
    default=None,
    help="Learning rate for local params if using SGD optimizer",
)
@click.option("--tensorboard/--no-tensorboard", "with_tensorboard", default=True)
@click.option(
    "--training-replies/--no-training-replies", "save_training_replies", default=False
)
@click.option(
    "--aggregated-params/--no-aggregated-params",
    "save_all_aggregated_params",
    default=False,
)
@click.option("--random-seed", type=int, envvar="RNG_SEED")
@click.option("--overwrite/--no-overwrite", default=False)
@click.option(
    "--print-run-tag",
    is_flag=True,
    help="Only print the run tag (results file name prefix) and exit.",
)
def main(**params):
    run_fedbiomed(**params)


if __name__ == "__main__":
    main()
