"""Detect unusual multivariate sensor patterns with Isolation Forest."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature",
    "Motor_current", "COMP", "DV_eletric", "Towers", "MPG", "LPS",
    "Pressure_switch", "Oil_level", "Caudal_impulses",
]
MODES = [0, 1, 2]
RANDOM_STATE = 42


def _save_figure(figure: plt.Figure, path: Path) -> None:
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Generated figure: {path}")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    input_path = project_root / "data" / "machine_clustered_data.csv"
    output_path = project_root / "data" / "machine_anomaly_data.csv"
    reports_directory = project_root / "reports"
    figures_directory = reports_directory / "figures"
    models_directory = project_root / "models"
    reports_directory.mkdir(parents=True, exist_ok=True)
    figures_directory.mkdir(parents=True, exist_ok=True)
    models_directory.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(input_path)
    required_columns = FEATURES + ["operating_mode"]
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(f"Required columns are missing: {missing_columns}")
    modes = sorted(data["operating_mode"].dropna().unique().tolist())
    if modes != MODES:
        raise ValueError(f"Expected operating modes {MODES}, found {modes}")

    print("Input dataset shape:", data.shape)
    print("Sensor features used:", FEATURES)

    # Median imputation handles occasional missing readings without fabricating
    # values from the anomaly labels or any supervised target.
    imputer = SimpleImputer(strategy="median")
    imputed_features = imputer.fit_transform(data[FEATURES])
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(imputed_features)
    joblib.dump(
        {"imputer": imputer, "scaler": scaler},
        models_directory / "anomaly_scaler.pkl",
    )

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=RANDOM_STATE,
    )
    predictions = model.fit_predict(scaled_features)
    # Isolation Forest's decision function is larger for normal points, so its
    # negation provides a severity score that increases with unusualness.
    data["anomaly_label"] = (predictions == -1).astype(int)
    data["anomaly_score"] = -model.decision_function(scaled_features)
    joblib.dump(model, models_directory / "isolation_forest.pkl")
    data.to_csv(output_path, index=False)

    anomaly_mask = data["anomaly_label"].eq(1)
    total_count = len(data)
    anomalous_count = int(anomaly_mask.sum())
    normal_count = total_count - anomalous_count
    anomaly_percentage = anomalous_count / total_count * 100
    anomaly_summary = pd.DataFrame(
        [
            {
                "total_observations": total_count,
                "normal_observations": normal_count,
                "anomalous_observations": anomalous_count,
                "anomaly_percentage": anomaly_percentage,
            }
        ]
    )
    anomaly_summary.to_csv(reports_directory / "anomaly_summary.csv", index=False)

    by_mode = (
        data.groupby("operating_mode")["anomaly_label"]
        .agg(
            total_observations="size",
            anomalous_observations="sum",
        )
        .reindex(MODES)
    )
    by_mode["normal_observations"] = (
        by_mode["total_observations"] - by_mode["anomalous_observations"]
    )
    by_mode["anomaly_percentage"] = (
        by_mode["anomalous_observations"] / by_mode["total_observations"] * 100
    )
    by_mode.reset_index().to_csv(
        reports_directory / "anomalies_by_operating_mode.csv", index=False
    )
    data.loc[anomaly_mask].to_csv(
        reports_directory / "anomalous_observations.csv", index=False
    )

    comparison = pd.DataFrame(
        {
            "feature": FEATURES,
            "normal_mean": data.loc[~anomaly_mask, FEATURES].mean().values,
            "anomaly_mean": data.loc[anomaly_mask, FEATURES].mean().values,
        }
    )
    comparison["difference"] = comparison["anomaly_mean"] - comparison["normal_mean"]
    comparison["absolute_difference"] = comparison["difference"].abs()
    comparison = comparison.sort_values("absolute_difference", ascending=False)
    comparison.to_csv(
        reports_directory / "anomaly_sensor_comparison.csv", index=False
    )

    sns.set_theme(style="whitegrid")
    figure, axis = plt.subplots(figsize=(10, 5))
    sns.histplot(
        data=data,
        x="anomaly_score",
        hue="anomaly_label",
        bins=60,
        stat="density",
        common_norm=False,
        palette={0: "steelblue", 1: "crimson"},
        ax=axis,
    )
    axis.set_title("Isolation Forest Anomaly Score Distribution")
    axis.set_xlabel("Anomaly severity score (higher is more unusual)")
    axis.legend(title="Anomaly label", labels=["Normal (0)", "Anomaly (1)"])
    figure.tight_layout()
    _save_figure(figure, figures_directory / "anomaly_distribution.png")

    figure, axis = plt.subplots(figsize=(8, 5))
    sns.barplot(
        data=by_mode.reset_index(),
        x="operating_mode",
        y="anomaly_percentage",
        color="darkorange",
        ax=axis,
    )
    axis.set_title("Anomaly Percentage by Operating Mode")
    axis.set_xlabel("Operating mode")
    axis.set_ylabel("Anomalies (%)")
    figure.tight_layout()
    _save_figure(figure, figures_directory / "anomalies_by_operating_mode.png")

    top_comparison = comparison.head(5).sort_values("absolute_difference")
    plot_data = top_comparison.set_index("feature")[["normal_mean", "anomaly_mean"]]
    figure, axis = plt.subplots(figsize=(10, 6))
    plot_data.plot(kind="barh", ax=axis, color=["steelblue", "crimson"])
    axis.set_title("Top 5 Normal-vs-Anomaly Sensor Differences")
    axis.set_xlabel("Mean sensor value")
    axis.set_ylabel("Sensor feature")
    axis.legend(title="Observation group")
    figure.tight_layout()
    _save_figure(figure, figures_directory / "anomaly_sensor_comparison.png")

    top_features = ", ".join(comparison.head(5)["feature"])
    concentration_mode = int(by_mode["anomaly_percentage"].idxmax())
    summary_lines = [
        "Anomaly Detection Summary",
        "==========================",
        "",
        f"Dataset size: {total_count:,} observations.",
        f"Number of sensor features: {len(FEATURES)}.",
        "Isolation Forest configuration: n_estimators=200, contamination='auto', "
        "random_state=42.",
        "Preprocessing: median imputation followed by StandardScaler.",
        "",
        f"Anomalous observations: {anomalous_count:,} ({anomaly_percentage:.4f}%).",
        f"Normal observations: {normal_count:,}.",
        "",
        "Anomalies by operating mode:",
        by_mode.to_string(),
        "",
        f"Top sensor differences: {top_features}.",
        "",
        "Interpretation: An anomaly represents an observation with an unusual "
        "multivariate sensor pattern. Mode "
        f"{concentration_mode} has the highest anomaly percentage, which is an "
        "observation about the detected data distribution and is not proof of "
        "failure or fault.",
    ]
    summary_path = reports_directory / "anomaly_detection_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("Anomaly count:", anomalous_count)
    print("Normal count:", normal_count)
    print("Anomaly percentage:", f"{anomaly_percentage:.4f}%")
    print("\nAnomalies by operating mode:")
    print(by_mode.to_string())
    print("\nTop 5 sensor differences:")
    print(comparison.head(5).to_string(index=False))
    print("\nOutput paths:")
    for path in (
        output_path,
        reports_directory / "anomaly_summary.csv",
        reports_directory / "anomalies_by_operating_mode.csv",
        reports_directory / "anomalous_observations.csv",
        reports_directory / "anomaly_sensor_comparison.csv",
        figures_directory / "anomaly_distribution.png",
        figures_directory / "anomalies_by_operating_mode.png",
        figures_directory / "anomaly_sensor_comparison.png",
        summary_path,
        models_directory / "anomaly_scaler.pkl",
        models_directory / "isolation_forest.pkl",
    ):
        print(path)


if __name__ == "__main__":
    main()
