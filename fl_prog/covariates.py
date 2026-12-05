import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

METHODS_WITH_FIT = {"regress"}

COL_AGE_AT_VISIT = "AGE_AT_VISIT"


def add_age_at_visit(
    df: pd.DataFrame, col_age: str, col_timepoint: str, max_time: float
) -> pd.DataFrame:
    """Add a ``COL_AGE_AT_VISIT`` column, in years.

    ``col_age`` is the age at the first visit and ``col_timepoint`` is the time since
    then in months divided by ``max_time``.
    """
    df[COL_AGE_AT_VISIT] = df[col_age] + df[col_timepoint] * max_time / 12
    return df


def get_matching_measures(measures: list[str], patterns: list[str]) -> list[str]:
    """Return the measures that match at least one regex in ``patterns``."""
    return [
        measure
        for measure in measures
        if any(re.match(pattern, measure) for pattern in patterns)
    ]


def fit_step(
    df: pd.DataFrame,
    step: dict[str, Any],
    measures: list[str],
    col_group: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Fit one adjustment step on ``df``.

    Returns the fitted parameters for each measure the step adjusts. Steps that need
    no fit return an empty dict.
    """
    match step["method"]:
        case "icv_ratio":
            return {}
        case "regress":
            return _fit_regress(df, step, measures, col_group)
        case method:
            raise ValueError(f"Unknown covariate adjustment method: {method}")


def apply_step(
    df: pd.DataFrame,
    step: dict[str, Any],
    measures: list[str],
    params: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Apply one adjustment step to ``df`` and return the adjusted copy.

    ``params`` is the output of ``fit_step`` for the same step.
    """
    df = df.copy()
    match step["method"]:
        case "icv_ratio":
            col_icv = step["covariate"]
            for measure in get_matching_measures(measures, step["patterns"]):
                df[measure] = df[measure] / df[col_icv]
        case "regress":
            for measure, params_measure in params.items():
                for covariate, coef in params_measure["coefs"].items():
                    mean = params_measure["means"][covariate]
                    df[measure] = df[measure] - coef * (df[covariate] - mean)
        case method:
            raise ValueError(f"Unknown covariate adjustment method: {method}")
    return df


def _fit_regress(
    df: pd.DataFrame,
    step: dict[str, Any],
    measures: list[str],
    col_group: str | None,
) -> dict[str, dict[str, Any]]:
    """Fit ``measure ~ 1 + covariates`` by least squares for each matching measure.

    Only rows whose group is in ``step["fit_groups"]`` are used, if given.
    """
    covariates: list[str] = step["covariates"]
    fit_groups: list[str] | None = step.get("fit_groups")
    if fit_groups is not None:
        if col_group is None:
            raise ValueError("col_group must be provided to fit on a subset of groups")
        df = df.loc[df[col_group].isin(fit_groups)]

    params = {}
    for measure in get_matching_measures(measures, step["patterns"]):
        df_fit = df[covariates + [measure]].dropna()
        if len(df_fit) <= len(covariates):
            raise ValueError(
                f"Not enough rows to regress {measure} on {covariates}: {len(df_fit)}"
            )
        model = LinearRegression().fit(df_fit[covariates], df_fit[measure])
        params[measure] = {
            "intercept": float(model.intercept_),
            "coefs": dict(zip(covariates, map(float, model.coef_), strict=True)),
            "means": {
                covariate: float(np.mean(df_fit[covariate])) for covariate in covariates
            },
            "n_rows": len(df_fit),
        }
    return params
