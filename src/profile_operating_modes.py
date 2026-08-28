"""Profile and interpret operating modes discovered by K-Means."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


FEATURES = [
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


def _save_figure(figure: plt.Figure, path: Path) -> None:
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Generated figure: {path}")


def _write_summary(
    path: Path,
    distribution: pd.DataFrame,
    means: pd.DataFrame,
    overall_means: pd.Series,
    distinguishing_features: list[str],
) -> None:
    lines = [
        "Operating Mode Summary",
        "======================",
        "",
        "K-Means discovered 3 operating modes, referred to here as Mode 0, "
        "Mode 1, and Mode 2.",
        "",
        "Mode distribution:",
    ]
    for row in distribution.itertuples(index=False):
        lines.append(
            f"- Mode {int(row.operating_mode)}: {int(row.observation_count):,} "
            f"observations ({row.percentage:.2f}%)."
        )

    lines.extend(["", "Mode characteristics:"])
    for mode in means.index:
        mode_values = means.loc[mode]
        highest = (mode_values - overall_means).abs().nlargest(3).index.tolist()
        details = ", ".join(
            f"{feature}={mode_values[feature]:.3f}" for feature in highest
        )
        lines.append(
            f"- Mode {int(mode)} differs most from the overall profile in "
            f"{details}."
        )

    lines.extend(
        [
            "",
            "Most distinguishing features:",
            "- " + ", ".join(distinguishing_features) + ".",
            "",
            "These descriptions report statistical differences between numeric "
            "clusters. They do not assign operational meanings such as failure, "
            "idle, or normal operation without further domain validation.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated report: {path}")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    input_path = project_root / "data" / "machine_clustered_data.csv"
    reports_directory = project_root / "reports"
    figures_directory = reports_directory / "figures"
    reports_directory.mkdir(parents=True, exist_ok=True)
    figures_directory.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(input_path)
    missing_columns = [
        column for column in FEATURES + ["operating_mode"] if column not in data
    ]
    if missing_columns:
        raise ValueError(f"Required columns are missing: {missing_columns}")

    modes = sorted(data["operating_mode"].dropna().unique())
    if modes != [0, 1, 2]:
        raise ValueError(f"Expected operating modes [0, 1, 2], found {modes}")
    if data["operating_mode"].isna().any():
        raise ValueError("operating_mode contains missing values.")

    mode_groups = data.groupby("operating_mode", sort=True)
    means = mode_groups[FEATURES].mean()
    standard_deviations = mode_groups[FEATURES].std()
    medians = mode_groups[FEATURES].median()
    distribution = (
        data["operating_mode"]
        .value_counts()
        .sort_index()
        .rename_axis("operating_mode")
        .reset_index(name="observation_count")
    )
    distribution["percentage"] = (
        distribution["observation_count"] / len(data) * 100
    )

    profile = distribution.set_index("operating_mode")
    for feature in FEATURES:
        profile[f"{feature}_mean"] = means[feature]
        profile[f"{feature}_std"] = standard_deviations[feature]
        profile[f"{feature}_median"] = medians[feature]
    profile.reset_index().to_csv(
        reports_directory / "operating_mode_profiles.csv", index=False
    )

    binary_rates = mode_groups[BINARY_FEATURES].mean().mul(100)
    binary_rates.insert(0, "percentage", distribution.set_index("operating_mode")["percentage"])
    binary_rates.reset_index().to_csv(
        reports_directory / "operating_mode_binary_rates.csv", index=False
    )

    overall_means = data[FEATURES].mean()
    overall_standard_deviations = data[FEATURES].std().replace(0, pd.NA)
    standardized_differences = (
        means.subtract(overall_means).abs().max() / overall_standard_deviations
    ).sort_values(ascending=False)
    distinguishing_features = standardized_differences.head(5).index.tolist()

    sns.set_theme(style="whitegrid")
    profile_z_scores = means.subtract(overall_means).divide(overall_standard_deviations)
    figure, axis = plt.subplots(figsize=(12, 7))
    sns.heatmap(profile_z_scores.T, cmap="coolwarm", center=0, annot=True, fmt=".2f", ax=axis)
    axis.set_title("Operating-Mode Sensor Profiles (Difference from Overall, Standard Deviations)")
    axis.set_xlabel("Operating mode")
    axis.set_ylabel("Feature")
    figure.tight_layout()
    _save_figure(figure, figures_directory / "operating_mode_sensor_profiles.png")

    figure, axis = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=data, x="operating_mode", y="Motor_current", ax=axis)
    axis.set_title("Motor Current by Operating Mode")
    figure.tight_layout()
    _save_figure(figure, figures_directory / "operating_mode_motor_current.png")

    figure, axis = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=data, x="operating_mode", y="Oil_temperature", ax=axis)
    axis.set_title("Oil Temperature by Operating Mode")
    figure.tight_layout()
    _save_figure(figure, figures_directory / "operating_mode_oil_temperature.png")

    figure, axis = plt.subplots(figsize=(12, 6))
    binary_rates[BINARY_FEATURES].T.plot(kind="bar", ax=axis)
    axis.set_title("Binary Operational Signal Activation by Operating Mode")
    axis.set_xlabel("Signal")
    axis.set_ylabel("Rate of value=1 (%)")
    axis.legend(title="Operating mode")
    figure.tight_layout()
    _save_figure(figure, figures_directory / "operating_mode_binary_signals.png")

    summary_path = reports_directory / "operating_mode_summary.txt"
    _write_summary(
        summary_path,
        distribution,
        means,
        overall_means,
        distinguishing_features,
    )

    print("Dataset shape:", data.shape)
    print("Operating modes found:", modes)
    print("\nMode distribution:")
    print(distribution.to_string(index=False))
    print("\nMajor feature differences:")
    for feature, score in standardized_differences.head(5).items():
        print(f"- {feature}: maximum mode separation = {score:.3f} overall standard deviations")
    print("\nOutput paths:")
    for path in (
        reports_directory / "operating_mode_profiles.csv",
        reports_directory / "operating_mode_binary_rates.csv",
        figures_directory / "operating_mode_sensor_profiles.png",
        figures_directory / "operating_mode_motor_current.png",
        figures_directory / "operating_mode_oil_temperature.png",
        figures_directory / "operating_mode_binary_signals.png",
        summary_path,
    ):
        print(path)


if __name__ == "__main__":
    main()
