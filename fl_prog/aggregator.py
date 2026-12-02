from collections.abc import Iterable, Mapping

import torch
from fedbiomed.researcher.aggregators.fedavg import FedAverage

from fl_prog.model import LogisticRegressionModelWithShift


def _get_biomarker_param_keys() -> set[str]:
    keys = set()
    for name in LogisticRegressionModelWithShift.population_param_names:
        keys.update({name, f"parametrizations.{name}.original"})
    return keys


class MissingBiomarkerFedAverage(FedAverage):
    """FedAvg that ignores a node's parameters for the biomarkers it is missing.

    ``missing_biomarkers`` maps node IDs to the names of the biomarkers (from
    ``cols_biomarker``) that have no data at that node.
    """

    def __init__(
        self,
        cols_biomarker: Iterable[str],
        missing_biomarkers: Mapping[str, Iterable[str]] | None = None,
    ):
        super().__init__()
        self.aggregator_name = "MissingBiomarkerFedAverage"
        cols_biomarker = list(cols_biomarker)
        self.n_biomarkers = len(cols_biomarker)
        self.missing_indices = {}
        for node_id, names in (missing_biomarkers or {}).items():
            unknown = set(names) - set(cols_biomarker)
            if unknown:
                raise ValueError(
                    f"Unknown missing biomarkers for node {node_id}: {sorted(unknown)}"
                )
            self.missing_indices[node_id] = [cols_biomarker.index(n) for n in names]
        self.biomarker_param_keys = _get_biomarker_param_keys()

    def aggregate(self, model_params, weights, *args, global_model=None, **kwargs):
        agg_params = super().aggregate(model_params, weights, *args, **kwargs)
        if not any(node_id in self.missing_indices for node_id in model_params):
            return agg_params

        node_ids = list(model_params)
        # weights[node, biomarker]: FedAvg weight, 0 where the biomarker is missing
        biomarker_weights = torch.tensor(
            [[float(weights[node_id])] * self.n_biomarkers for node_id in node_ids]
        )
        for i_node, node_id in enumerate(node_ids):
            biomarker_weights[i_node, self.missing_indices.get(node_id, [])] = 0
        totals = biomarker_weights.sum(dim=0)
        has_data = totals > 0
        if not has_data.all() and global_model is None:
            raise ValueError(
                "Some biomarkers are missing at every node and no global model was "
                "given to keep their values"
            )
        proportions = biomarker_weights / torch.where(has_data, totals, 1)

        for key in agg_params:
            if key not in self.biomarker_param_keys:
                continue
            stacked = torch.stack(
                [torch.as_tensor(model_params[node_id][key]) for node_id in node_ids]
            ).float()
            value = (proportions * stacked).sum(dim=0)
            if not has_data.all():
                previous = torch.as_tensor(global_model[key]).float()
                value = torch.where(has_data, value, previous)
            agg_params[key] = value
        return agg_params
