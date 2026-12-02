import polars as pl
from fedbiomed.common.dataset import TabularDataset


class TabularDatasetWithEmptyColumns(TabularDataset):
    """Tabular dataset that reads numeric columns with many missing values.

    Fed-BioMed reads CSV files with polars' default type inference, which reads a
    column as strings if it is empty or starts with more than 100 missing values.
    Fed-BioMed doesn't let us pass polars read options, so this class converts such
    columns to floats before the parent class checks that columns are numeric.
    """

    def _get_item_from_sample(self, sample: pl.DataFrame, columns):
        # --- Added: cast string columns whose values are all numbers or missing ---
        if isinstance(columns, list):
            casts = []
            for col in columns:
                if sample.schema[col] not in (pl.String, pl.Null):
                    continue
                try:
                    casts.append(sample[col].cast(pl.Float64, strict=True))
                except pl.exceptions.InvalidOperationError:
                    pass  # real strings: leave them for the parent's error
            if casts:
                sample = sample.with_columns(casts)
        # --- Unchanged: parent behaviour (column selection and numeric check) ---
        return super()._get_item_from_sample(sample, columns)
