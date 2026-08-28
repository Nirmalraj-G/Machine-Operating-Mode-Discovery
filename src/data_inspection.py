"""Inspect and validate the raw MetroPT-3 Air Compressor dataset."""

from pathlib import Path

import pandas as pd


HIGH_MISSINGNESS_THRESHOLD = 0.50
NAME_HINTS = ("timestamp", "datetime", "date", "time")
EVENT_HINTS = (
    "event",
    "failure",
    "fail",
    "fault",
    "maintenance",
    "alarm",
    "error",
    "target",
    "label",
    "class",
)
IDENTIFIER_HINTS = ("id", "index", "unnamed")


def _columns_by_name(columns: list[str], hints: tuple[str, ...]) -> list[str]:
    """Find columns whose names contain one of the supplied hints."""
    return [
        column
        for column in columns
        if any(hint in column.lower() for hint in hints)
    ]


def _timestamp_columns(data: pd.DataFrame) -> list[str]:
    """Identify date-like columns from names and object/datetime values."""
    columns = _columns_by_name(list(data.columns), NAME_HINTS)
    for column in data.select_dtypes(include=["object", "string"]).columns:
        if column in columns:
            continue
        parsed = pd.to_datetime(data[column], errors="coerce")
        if parsed.notna().mean() >= 0.90:
            columns.append(column)
    return columns


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    input_path = project_root / "data" / "MetroPT3(AirCompressor).csv"
    data = pd.read_csv(input_path)
    columns = list(data.columns)

    numerical_columns = list(data.select_dtypes(include="number").columns)
    timestamp_columns = _timestamp_columns(data)
    categorical_columns = [
        column
        for column in data.select_dtypes(
            include=["object", "string", "category", "bool"]
        ).columns
        if column not in timestamp_columns
    ]
    event_columns = _columns_by_name(columns, EVENT_HINTS)

    missing_counts = data.isna().sum()
    missing_percentages = (missing_counts / len(data) * 100).round(2)
    duplicate_rows = int(data.duplicated().sum())

    print("Dataset shape:", data.shape)
    print("\nColumn names:")
    for column in columns:
        print(f"- {column}")
    print("\nFirst 5 rows:")
    print(data.head().to_string())
    print("\nData types:")
    print(data.dtypes.to_string())
    print("\nMissing-value counts:")
    print(missing_counts.to_string())
    print("\nMissing-value percentages:")
    print(missing_percentages.to_string())
    print("\nDuplicate rows:", duplicate_rows)
    print("\nDescriptive statistics for numerical columns:")
    if numerical_columns:
        print(data.describe(include="number").to_string())
    else:
        print("No numerical columns found.")

    print("\nIdentified column groups:")
    print("Timestamp/date columns:", timestamp_columns or "None found")
    sensor_columns = [
        column
        for column in numerical_columns
        if column not in _columns_by_name(columns, IDENTIFIER_HINTS)
    ]
    print("Numerical sensor columns:", sensor_columns or "None found")
    print("Categorical columns:", categorical_columns or "None found")
    print("Event/failure/maintenance columns:", event_columns or "None found")

    print("\nNumerical-column value checks:")
    negative_columns = []
    constant_columns = []
    for column in numerical_columns:
        values = data[column]
        if (values < 0).any():
            negative_columns.append(column)
        if values.nunique(dropna=False) <= 1:
            constant_columns.append(column)
        print(
            f"{column}: "
            f"min={values.min():.6g}, max={values.max():.6g}, "
            f"mean={values.mean():.6g}, median={values.median():.6g}, "
            f"std={values.std():.6g}"
        )

    high_missing_columns = [
        column
        for column, percentage in missing_percentages.items()
        if percentage >= HIGH_MISSINGNESS_THRESHOLD * 100
    ]
    duplicate_timestamp_count = None
    duplicate_timestamp_columns = []
    for column in timestamp_columns:
        duplicate_count = int(data[column].duplicated().sum())
        if duplicate_count:
            duplicate_timestamp_columns.append((column, duplicate_count))
        duplicate_timestamp_count = (
            duplicate_count
            if duplicate_timestamp_count is None
            else duplicate_timestamp_count
        )

    suspicious_columns = set(
        timestamp_columns
        + event_columns
        + constant_columns
        + high_missing_columns
        + _columns_by_name(columns, IDENTIFIER_HINTS)
    )

    print("\nValidation checks:")
    print("Negative numeric values:", negative_columns or "None found")
    print("Constant-value columns:", constant_columns or "None found")
    print(
        "Extremely high missingness (>= 50%):",
        high_missing_columns or "None found",
    )
    print(
        "Duplicate timestamps:",
        duplicate_timestamp_columns or "None found",
    )
    print(
        "Potentially unsuitable clustering columns:",
        sorted(suspicious_columns) or "None identified",
    )

    print("\nInspection summary:")
    print(
        f"Inspected {len(data):,} rows and {len(columns)} columns without modifying "
        "the source file. Found "
        f"{len(numerical_columns)} numerical, {len(categorical_columns)} categorical, "
        f"and {len(timestamp_columns)} timestamp/date columns. "
        f"There are {duplicate_rows:,} duplicate rows and "
        f"{int(missing_counts.sum()):,} missing values. "
        "Timestamp, identifier, event-related, constant, and highly incomplete "
        "columns should be reviewed before clustering; no target variable was created."
    )


if __name__ == "__main__":
    main()
