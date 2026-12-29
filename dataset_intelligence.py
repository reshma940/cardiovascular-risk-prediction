from pathlib import Path

import pandas as pd


def load_dataset(path):
    """Load the available CSV without silently filling or dropping its values."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    return pd.read_csv(dataset_path, na_values=["?"])


def describe_dataset(dataframe, target_column):
    """Return observed dataset metadata; no values are inferred or fabricated."""
    return {
        "records": len(dataframe),
        "columns": len(dataframe.columns),
        "feature_count": sum(column != target_column for column in dataframe.columns),
        "missing_values": int(dataframe.isna().sum().sum()),
        "duplicate_records": int(dataframe.duplicated().sum()),
        "target_available": target_column in dataframe.columns,
        "column_types": dataframe.dtypes.astype(str),
        "missing_by_column": dataframe.isna().sum(),
        "numeric_summary": dataframe.describe(include="number").transpose(),
    }
