"""Prepare the MetroPT-3 data for unsupervised operating-mode discovery."""

from pathlib import Path

import pandas as pd


CONTINUOUS_FEATURES = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
]
BINARY_FEATURES = [
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
]
CLUSTERING_FEATURES = CONTINUOUS_FEATURES + BINARY_FEATURES


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    input_path = project_root / "data" / "MetroPT3(AirCompressor).csv"
    output_path = project_root / "data" / "machine_clustering_data.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(input_path, parse_dates=["timestamp"])
    original_shape = data.shape
    data = data.sort_values("timestamp").drop(columns=["Unnamed: 0"])

    available_features = [
        column for column in CLUSTERING_FEATURES if column in data.columns
    ]
    missing_features = [
        column for column in CLUSTERING_FEATURES if column not in data.columns
    ]
    if missing_features:
        raise ValueError(f"Required clustering columns are missing: {missing_features}")

    aggregated = (
        data.set_index("timestamp")[available_features]
        .resample("1min")
        .mean()
    )

    # Fill only gaps created by empty time windows or source missing values.
    if aggregated.isna().any().any():
        aggregated = aggregated.ffill().bfill()

    # Rows still incomplete cannot be passed to a clustering algorithm.
    aggregated = aggregated.dropna(subset=available_features)
    aggregated = aggregated.reset_index()
    aggregated["hour_of_day"] = aggregated["timestamp"].dt.hour
    aggregated["day_of_week"] = aggregated["timestamp"].dt.dayofweek
    aggregated = aggregated[
        ["timestamp", "hour_of_day", "day_of_week"] + available_features
    ]

    aggregated.to_csv(output_path, index=False)

    print("Original dataset shape:", original_shape)
    print("Aggregated dataset shape:", aggregated.shape)
    print(
        "Time range:",
        aggregated["timestamp"].min(),
        "to",
        aggregated["timestamp"].max(),
    )
    print("\nClustering feature names:")
    print(CLUSTERING_FEATURES)
    print("\nMissing-value counts after preparation:")
    print(aggregated.isna().sum().to_string())
    print("\nDescriptive statistics of clustering features:")
    print(aggregated[CLUSTERING_FEATURES].describe().to_string())
    print("\nOutput path:", output_path)


if __name__ == "__main__":
    main()
