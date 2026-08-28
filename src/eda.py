"""Exploratory data analysis for the MetroPT-3 Air Compressor dataset."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


SENSOR_COLUMNS = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
]


def _save_figure(figure: plt.Figure, output_directory: Path, filename: str) -> Path:
    """Save one EDA figure and return its path."""
    output_path = output_directory / filename
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Generated figure: {output_path}")
    return output_path


def _plot_sensor_distributions(
    data: pd.DataFrame, sensor_columns: list[str], output_directory: Path
) -> None:
    figure, axes = plt.subplots(4, 4, figsize=(16, 13))
    axes_list = list(axes.flat)
    for axis, column in zip(axes_list, sensor_columns):
        sns.histplot(data[column].dropna(), bins=40, ax=axis, color="steelblue")
        axis.set_title(column)
        axis.set_xlabel("")
    for axis in axes_list[len(sensor_columns) :]:
        axis.set_visible(False)
    figure.suptitle("Sensor Distributions", fontsize=16)
    figure.tight_layout()
    _save_figure(figure, output_directory, "sensor_distributions.png")


def _plot_correlation_heatmap(
    data: pd.DataFrame, sensor_columns: list[str], output_directory: Path
) -> None:
    correlation = data[sensor_columns].corr()
    figure, axis = plt.subplots(figsize=(13, 10))
    sns.heatmap(correlation, cmap="coolwarm", center=0, ax=axis)
    axis.set_title("Sensor Correlation Matrix")
    figure.tight_layout()
    _save_figure(figure, output_directory, "correlation_heatmap.png")


def _plot_single_distribution(
    data: pd.DataFrame,
    column: str,
    title: str,
    filename: str,
    output_directory: Path,
    color: str,
) -> None:
    figure, axis = plt.subplots(figsize=(9, 5))
    sns.histplot(data[column].dropna(), bins=50, kde=True, ax=axis, color=color)
    axis.set_title(title)
    axis.set_xlabel(column)
    figure.tight_layout()
    _save_figure(figure, output_directory, filename)


def _plot_pressure_distributions(
    data: pd.DataFrame, pressure_columns: list[str], output_directory: Path
) -> None:
    figure, axes = plt.subplots(
        len(pressure_columns), 1, figsize=(10, 3 * len(pressure_columns))
    )
    axes = [axes] if len(pressure_columns) == 1 else list(axes)
    for axis, column in zip(axes, pressure_columns):
        sns.histplot(data[column].dropna(), bins=50, kde=True, ax=axis)
        axis.set_title(f"{column} Distribution")
        axis.set_xlabel(column)
    figure.tight_layout()
    _save_figure(figure, output_directory, "pressure_distributions.png")


def _plot_sensor_behavior_over_time(
    data: pd.DataFrame, sensor_columns: list[str], output_directory: Path
) -> None:
    time_series_columns = [
        column
        for column in ["TP2", "TP3", "Oil_temperature", "Motor_current"]
        if column in sensor_columns
    ]
    time_series = (
        data.set_index("timestamp")[time_series_columns]
        .resample("6h")
        .mean()
    )
    figure, axes = plt.subplots(
        len(time_series_columns), 1, figsize=(14, 10), sharex=True
    )
    axes = [axes] if len(time_series_columns) == 1 else list(axes)
    for axis, column in zip(axes, time_series_columns):
        axis.plot(time_series.index, time_series[column], linewidth=0.8)
        axis.set_ylabel(column)
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("Timestamp")
    figure.suptitle("Sensor Behavior Over Time", fontsize=16)
    figure.tight_layout()
    _save_figure(figure, output_directory, "sensor_behavior_over_time.png")


def _plot_binary_distributions(
    data: pd.DataFrame, binary_columns: list[str], output_directory: Path
) -> None:
    figure, axes = plt.subplots(
        len(binary_columns), 1, figsize=(10, 2.8 * len(binary_columns))
    )
    axes = [axes] if len(binary_columns) == 1 else list(axes)
    for axis, column in zip(axes, binary_columns):
        counts = data[column].value_counts(dropna=False).sort_index()
        sns.barplot(
            x=counts.index.astype(str),
            y=counts.values,
            ax=axis,
            color="darkorange",
        )
        axis.set_title(f"{column} Value Distribution")
        axis.set_xlabel("Value")
        axis.set_ylabel("Count")
    figure.tight_layout()
    _save_figure(figure, output_directory, "binary_operational_distributions.png")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    input_path = project_root / "data" / "MetroPT3(AirCompressor).csv"
    output_directory = project_root / "reports" / "figures"
    output_directory.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(input_path, parse_dates=["timestamp"])
    available_sensor_columns = [
        column for column in SENSOR_COLUMNS if column in data.columns
    ]
    missing_expected_columns = [
        column for column in SENSOR_COLUMNS if column not in data.columns
    ]
    if missing_expected_columns:
        print("Expected sensor columns not present:", missing_expected_columns)

    numerical_columns = data[available_sensor_columns].select_dtypes(
        include="number"
    ).columns.tolist()
    binary_columns = [
        column
        for column in numerical_columns
        if data[column].dropna().isin([0, 1]).all()
    ]
    pressure_columns = [
        column
        for column in ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs"]
        if column in numerical_columns
    ]

    print("Dataset shape:", data.shape)
    print(
        "Date/time range:",
        data["timestamp"].min(),
        "to",
        data["timestamp"].max(),
    )
    print("\nNumerical columns:")
    print(numerical_columns)
    print("\nMissing-value counts:")
    print(data.isna().sum().to_string())
    print("\nDescriptive statistics:")
    print(data[numerical_columns].describe().to_string())
    print("\nUnique-value counts:")
    print(data[available_sensor_columns].nunique(dropna=False).to_string())
    print("\nMean and standard deviation:")
    print(data[numerical_columns].agg(["mean", "std"]).T.to_string())
    print("\nCorrelation matrix for sensor variables:")
    print(data[numerical_columns].corr().to_string())
    print("\nBinary operational columns:")
    print(binary_columns or "None found")

    sns.set_theme(style="whitegrid")
    _plot_sensor_distributions(data, numerical_columns, output_directory)
    _plot_correlation_heatmap(data, numerical_columns, output_directory)
    if "Motor_current" in numerical_columns:
        _plot_single_distribution(
            data,
            "Motor_current",
            "Motor Current Distribution",
            "motor_current_distribution.png",
            output_directory,
            "seagreen",
        )
    if "Oil_temperature" in numerical_columns:
        _plot_single_distribution(
            data,
            "Oil_temperature",
            "Oil Temperature Distribution",
            "oil_temperature_distribution.png",
            output_directory,
            "firebrick",
        )
    if pressure_columns:
        _plot_pressure_distributions(data, pressure_columns, output_directory)
    _plot_sensor_behavior_over_time(data, numerical_columns, output_directory)
    if binary_columns:
        _plot_binary_distributions(data, binary_columns, output_directory)

    print("\nEDA summary:")
    print(
        f"Analyzed {len(data):,} observations across {len(numerical_columns)} "
        f"sensor/operational columns from {data['timestamp'].min()} to "
        f"{data['timestamp'].max()}. Identified {len(binary_columns)} binary "
        "operational signals. The raw CSV was not modified, and no clustering "
        "or modeling was performed."
    )


if __name__ == "__main__":
    main()
