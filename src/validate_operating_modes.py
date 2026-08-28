"""Validate separation and interpretability of discovered operating modes."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature",
    "Motor_current", "COMP", "DV_eletric", "Towers", "MPG", "LPS",
    "Pressure_switch", "Oil_level", "Caudal_impulses",
]
MODES = [0, 1, 2]
RANDOM_STATE = 42
PCA_SAMPLE_SIZE = 10_000


def _save_figure(figure: plt.Figure, path: Path) -> None:
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Generated figure: {path}")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    input_path = project_root / "data" / "machine_clustered_data.csv"
    reports_directory = project_root / "reports"
    figures_directory = reports_directory / "figures"
    reports_directory.mkdir(parents=True, exist_ok=True)
    figures_directory.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(input_path)
    required_columns = FEATURES + ["operating_mode"]
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(f"Required columns are missing: {missing_columns}")
    if data[required_columns].isna().any().any():
        raise ValueError("Validation features or operating_mode contain missing values.")

    modes = sorted(data["operating_mode"].unique().tolist())
    if modes != MODES:
        raise ValueError(f"Expected operating modes {MODES}, found {modes}")

    groups = data.groupby("operating_mode", sort=True)
    counts = groups.size().reindex(MODES)
    distribution = pd.DataFrame(
        {"count": counts, "percentage": counts / len(data) * 100}
    )
    means = groups[FEATURES].mean().reindex(MODES)
    standard_deviations = groups[FEATURES].std().reindex(MODES)
    medians = groups[FEATURES].median().reindex(MODES)

    validation = distribution.copy()
    for feature in FEATURES:
        validation[f"{feature}_mean"] = means[feature]
        validation[f"{feature}_std"] = standard_deviations[feature]
        validation[f"{feature}_median"] = medians[feature]
    validation.reset_index(names="operating_mode").to_csv(
        reports_directory / "operating_mode_validation.csv", index=False
    )

    overall_standard_deviation = data[FEATURES].std()
    separation = (
        means.max() - means.min()
    ).divide(overall_standard_deviation.replace(0, pd.NA))
    separation_report = pd.DataFrame(
        {
            "feature": FEATURES,
            "mode 0 mean": means.loc[0, FEATURES].values,
            "mode 1 mean": means.loc[1, FEATURES].values,
            "mode 2 mean": means.loc[2, FEATURES].values,
            "overall standard deviation": overall_standard_deviation.values,
            "separation score": separation.values,
        }
    ).sort_values("separation score", ascending=False)
    separation_report["ranking"] = range(1, len(separation_report) + 1)
    separation_report.to_csv(
        reports_directory / "operating_mode_separation.csv", index=False
    )

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(data[FEATURES])
    standardized_means = pd.DataFrame(
        scaler.transform(means), index=MODES, columns=FEATURES
    )
    sns.set_theme(style="whitegrid")
    figure, axis = plt.subplots(figsize=(14, 6))
    sns.heatmap(
        standardized_means,
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".2f",
        ax=axis,
    )
    axis.set_title("Standardized Mean Sensor Values by Operating Mode")
    axis.set_xlabel("Sensor feature")
    axis.set_ylabel("Operating mode")
    figure.tight_layout()
    _save_figure(figure, figures_directory / "operating_mode_sensor_heatmap.png")

    top_features = separation_report.head(5)["feature"].tolist()
    top_means = means[top_features].T
    figure, axis = plt.subplots(figsize=(12, 6))
    top_means.plot(kind="bar", ax=axis)
    axis.set_title("Top 5 Features Separating Operating Modes")
    axis.set_xlabel("Feature")
    axis.set_ylabel("Mean value")
    axis.legend(title="Operating mode")
    figure.tight_layout()
    _save_figure(figure, figures_directory / "top_mode_separation_features.png")

    sample_size = min(PCA_SAMPLE_SIZE, len(data))
    sample = data.sample(n=sample_size, random_state=RANDOM_STATE)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca_coordinates = pca.fit_transform(scaled_features[sample.index])
    pca_data = pd.DataFrame(
        {
            "component_1": pca_coordinates[:, 0],
            "component_2": pca_coordinates[:, 1],
            "operating_mode": sample["operating_mode"].to_numpy(),
        }
    )
    figure, axis = plt.subplots(figsize=(9, 7))
    sns.scatterplot(
        data=pca_data,
        x="component_1",
        y="component_2",
        hue="operating_mode",
        hue_order=MODES,
        palette="deep",
        alpha=0.45,
        s=18,
        linewidth=0,
        ax=axis,
    )
    axis.set_title("PCA Visualization of Discovered Operating Modes")
    axis.legend(title="Operating mode")
    figure.tight_layout()
    _save_figure(figure, figures_directory / "operating_mode_pca.png")

    top_feature_text = ", ".join(top_features)
    appears_separated = bool(separation_report["separation score"].head(5).mean() >= 1)
    summary_lines = [
        "Operating Mode Validation Summary",
        "==================================",
        "",
        "K-Means discovered 3 operating modes: Mode 0, Mode 1, and Mode 2.",
        "",
        "Mode distribution:",
    ]
    for mode in MODES:
        summary_lines.append(
            f"- Mode {mode}: {int(distribution.loc[mode, 'count']):,} observations "
            f"({distribution.loc[mode, 'percentage']:.2f}%)."
        )
    summary_lines.extend(
        [
            "",
            f"Strongest separating features by maximum mean difference relative "
            f"to overall standard deviation: {top_feature_text}.",
            f"PCA explained variance ratio: component 1 = {pca.explained_variance_ratio_[0]:.6f}, "
            f"component 2 = {pca.explained_variance_ratio_[1]:.6f}; combined = "
            f"{pca.explained_variance_ratio_.sum():.6f}.",
            "",
            "Conclusion: The modes appear reasonably separated based on the "
            f"calculated feature evidence: {'yes' if appears_separated else 'not conclusively'}. "
            "This conclusion describes statistical separation only and does not "
            "assign physical machine-state names.",
        ]
    )
    summary_path = reports_directory / "operating_mode_validation_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("Dataset shape:", data.shape)
    print("Operating modes found:", modes)
    print("\nMode distribution:")
    print(distribution.to_string())
    print("\nTop separating features:")
    print(separation_report.head(5).to_string(index=False))
    print(
        "\nPCA explained variance ratio:",
        pca.explained_variance_ratio_.tolist(),
    )
    print("\nOutput paths:")
    for path in (
        reports_directory / "operating_mode_validation.csv",
        reports_directory / "operating_mode_separation.csv",
        figures_directory / "operating_mode_sensor_heatmap.png",
        figures_directory / "top_mode_separation_features.png",
        figures_directory / "operating_mode_pca.png",
        summary_path,
    ):
        print(path)


if __name__ == "__main__":
    main()
