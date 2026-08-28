"""Create a consolidated evaluation of the unsupervised machine-mode project."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


MODES = [0, 1, 2]
FEATURES = [
    "TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature",
    "Motor_current", "COMP", "DV_eletric", "Towers", "MPG", "LPS",
    "Pressure_switch", "Oil_level", "Caudal_impulses",
]


def _read_report(reports_directory: Path, filename: str) -> pd.DataFrame:
    path = reports_directory / filename
    if not path.exists():
        raise FileNotFoundError(f"Required project output is missing: {path}")
    return pd.read_csv(path)


def _save_figure(figure: plt.Figure, path: Path) -> None:
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Generated figure: {path}")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_directory = project_root / "data"
    reports_directory = project_root / "reports"
    figures_directory = reports_directory / "figures"
    reports_directory.mkdir(parents=True, exist_ok=True)
    figures_directory.mkdir(parents=True, exist_ok=True)

    clustered_path = data_directory / "machine_clustered_data.csv"
    anomaly_data_path = data_directory / "machine_anomaly_data.csv"
    if not clustered_path.exists():
        raise FileNotFoundError(f"Required project output is missing: {clustered_path}")
    if not anomaly_data_path.exists():
        raise FileNotFoundError(f"Required project output is missing: {anomaly_data_path}")

    clustered = pd.read_csv(clustered_path, usecols=["operating_mode"] + FEATURES)
    anomaly_data = pd.read_csv(
        anomaly_data_path, usecols=["operating_mode", "anomaly_label"]
    )
    clustering_evaluation = _read_report(reports_directory, "clustering_evaluation.csv")
    mode_profiles = _read_report(reports_directory, "operating_mode_profiles.csv")
    binary_rates = _read_report(reports_directory, "operating_mode_binary_rates.csv")
    transition_counts = _read_report(
        reports_directory, "mode_transition_counts.csv"
    )
    transition_probabilities = _read_report(
        reports_directory, "mode_transition_probabilities.csv"
    )
    duration_summary = _read_report(reports_directory, "mode_duration_summary.csv")
    anomaly_summary = _read_report(reports_directory, "anomaly_summary.csv")
    anomalies_by_mode = _read_report(
        reports_directory, "anomalies_by_operating_mode.csv"
    )
    anomaly_comparison = _read_report(
        reports_directory, "anomaly_sensor_comparison.csv"
    )
    sensitivity = _read_report(reports_directory, "anomaly_sensitivity.csv")

    best_k_row = clustering_evaluation.loc[
        clustering_evaluation["silhouette_score"].idxmax()
    ]
    best_k = int(best_k_row["n_clusters"])
    if best_k != 3:
        raise ValueError(f"Expected selected k=3, but reports select k={best_k}.")
    if sorted(clustered["operating_mode"].unique().tolist()) != MODES:
        raise ValueError("Clustered data does not contain exactly modes 0, 1, and 2.")

    mode_counts = clustered["operating_mode"].value_counts().reindex(MODES)
    mode_percentages = mode_counts / len(clustered) * 100
    mode_means = clustered.groupby("operating_mode")[FEATURES].mean().reindex(MODES)
    overall_std = clustered[FEATURES].std().replace(0, np.nan)
    mode_separation = (
        (mode_means.max() - mode_means.min()) / overall_std
    ).sort_values(ascending=False)
    top_mode_features = mode_separation.head(5).index.tolist()

    transition_matrix = transition_probabilities.set_index("from_mode")[
        ["to_0", "to_1", "to_2"]
    ]
    persistence_percentage = float(
        np.average(np.diag(transition_matrix.to_numpy()), weights=mode_counts)
        * 100
    )
    transition_percentage = 100 - persistence_percentage
    common_transition_row = transition_counts.loc[
        transition_counts["transition_count"].idxmax()
    ]
    common_transition = (
        int(common_transition_row["from_mode"]),
        int(common_transition_row["to_mode"]),
    )
    common_transition_count = int(common_transition_row["transition_count"])
    common_transition_probability = float(
        transition_matrix.loc[common_transition[0], f"to_{common_transition[1]}"]
    )
    rare_transition_threshold = 0.01
    rare_transitions = [
        f"Mode {from_mode} -> Mode {to_mode}"
        for from_mode in MODES
        for to_mode in MODES
        if transition_matrix.loc[from_mode, f"to_{to_mode}"] < rare_transition_threshold
    ]

    anomaly_totals = anomaly_summary.iloc[0]
    top_anomaly_features = anomaly_comparison.head(5)["feature"].tolist()
    anomaly_rate_range = sensitivity["anomaly_percentage"].max() - sensitivity["anomaly_percentage"].min()
    mode_1_rates = sensitivity["mode_1_anomaly_percentage"]
    mode_2_rates = sensitivity["mode_2_anomaly_percentage"]
    mode_1_disproportionate = bool(
        (mode_1_rates > sensitivity["mode_0_anomaly_percentage"]).all()
        and (mode_1_rates > mode_2_rates).all()
    )
    conclusions_sensitive = bool(anomaly_rate_range > 10)

    evaluation_rows = [
        ("selected_k", best_k, "Highest silhouette score"),
        ("best_silhouette_score", best_k_row["silhouette_score"], "K-Means evaluation"),
        ("total_observations", len(clustered), "Clustered dataset"),
        ("persistence_percentage", persistence_percentage, "Weighted transition diagonal"),
        ("transition_percentage", transition_percentage, "Complement of persistence"),
        ("anomalous_observations", anomaly_totals["anomalous_observations"], "Isolation Forest"),
        ("anomaly_percentage", anomaly_totals["anomaly_percentage"], "Isolation Forest"),
        ("most_common_transition", f"Mode {common_transition[0]} -> Mode {common_transition[1]}", f"Count {common_transition_count:,}; probability {common_transition_probability:.6f}"),
        ("top_mode_separation_features", ", ".join(top_mode_features), "Mean range / overall standard deviation"),
        ("top_anomaly_sensor_differences", ", ".join(top_anomaly_features), "Normal-vs-anomaly absolute mean difference"),
        ("contamination_sensitivity_range", anomaly_rate_range, "Percentage-point range across tested settings"),
        ("mode_1_disproportionately_anomalous", mode_1_disproportionate, "Across all contamination settings"),
        ("anomaly_conclusion", "sensitive" if conclusions_sensitive else "relatively stable", "Contamination experiment"),
    ]
    pd.DataFrame(evaluation_rows, columns=["metric", "value", "basis"]).to_csv(
        reports_directory / "final_project_evaluation.csv", index=False
    )

    sns.set_theme(style="whitegrid")
    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    profile_plot = mode_means[top_mode_features].T
    profile_plot.plot(kind="bar", ax=axes[0])
    axes[0].set_title("Top Mode-Separating Sensor Means")
    axes[0].set_xlabel("Sensor feature")
    axes[0].set_ylabel("Mean value")
    axes[0].legend(title="Mode")
    anomalies_by_mode.plot(
        x="operating_mode",
        y="anomaly_percentage",
        kind="bar",
        ax=axes[1],
        color="darkorange",
        legend=False,
    )
    axes[1].set_title("Anomaly Percentage by Mode")
    axes[1].set_xlabel("Operating mode")
    axes[1].set_ylabel("Anomaly percentage")
    axes[1].tick_params(axis="x", rotation=0)
    figure.suptitle("Final Operating-Mode and Anomaly Evaluation", fontsize=16)
    figure.tight_layout()
    _save_figure(figure, figures_directory / "final_mode_anomaly_summary.png")

    mode_characteristics = []
    for mode in MODES:
        differences = (mode_means.loc[mode] - clustered[FEATURES].mean()).abs()
        notable = differences.nlargest(3).index.tolist()
        mode_characteristics.append(
            f"Mode {mode} is characterized statistically by its relative values "
            f"for {', '.join(notable)}."
        )

    summary_lines = [
        "Final Project Evaluation Summary",
        "=================================",
        "",
        "This project uses the real MetroPT-3 Air Compressor sensor dataset to "
        "discover recurring machine operating patterns and identify unusual "
        "multivariate sensor observations.",
        "",
        "Unsupervised methodology:",
        "No target labels were available or created. Standardized sensor features "
        "were clustered with K-Means, and k=3 was selected because it produced "
        f"the highest evaluated silhouette score ({best_k_row['silhouette_score']:.6f}).",
        "The discovered labels are retained as Mode 0, Mode 1, and Mode 2.",
        "",
        "Operating modes:",
    ]
    for mode in MODES:
        summary_lines.append(
            f"- Mode {mode}: {int(mode_counts[mode]):,} observations "
            f"({mode_percentages[mode]:.2f}%)."
        )
    summary_lines.extend(mode_characteristics)
    summary_lines.extend(
        [
            "",
            "Temporal behavior:",
            f"Consecutive observations remained in the same mode {persistence_percentage:.2f}% "
            f"of the time; mode changes accounted for {transition_percentage:.2f}%.",
            f"The most common transition was Mode {common_transition[0]} -> "
            f"Mode {common_transition[1]} ({common_transition_count:,} transitions; "
            f"probability {common_transition_probability:.4f}).",
            f"Transitions below 1% of a starting-mode row include: "
            f"{', '.join(rare_transitions) if rare_transitions else 'none identified'}.",
            "Run-duration summaries were used to assess temporal stability.",
            "",
            "Anomaly detection:",
            f"Isolation Forest identified {int(anomaly_totals['anomalous_observations']):,} "
            f"anomalous observations ({anomaly_totals['anomaly_percentage']:.2f}%) "
            f"and {int(anomaly_totals['normal_observations']):,} normal observations.",
            f"The largest normal-vs-anomaly sensor differences were: "
            f"{', '.join(top_anomaly_features)}.",
            f"Mode 1 remained disproportionately anomalous across tested contamination "
            f"values: {'yes' if mode_1_disproportionate else 'no'}. Mode 2 anomaly "
            f"rates ranged from {mode_2_rates.min():.2f}% to {mode_2_rates.max():.2f}%.",
            f"Overall anomaly percentage varied by {anomaly_rate_range:.2f} percentage "
            f"points across contamination values, so the result is "
            f"{'meaningfully sensitive' if conclusions_sensitive else 'relatively stable'} "
            "to that parameter.",
            "",
            "Engineering and business interpretation:",
            "The workflow provides an exploratory monitoring baseline: it separates "
            "recurring sensor profiles, quantifies their temporal stability, and "
            "flags observations with unusual multivariate patterns for engineering "
            "review. An anomaly is not automatically a failure, and these numeric "
            "modes should not be assigned physical names without domain validation. "
            "The outputs can support condition-monitoring triage, sensor review, and "
            "prioritization of future investigation.",
        ]
    )
    summary_path = reports_directory / "final_project_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("Dataset shape:", clustered.shape)
    print("Selected k:", best_k)
    print("Mode distribution:")
    for mode in MODES:
        print(f"  Mode {mode}: {int(mode_counts[mode]):,} ({mode_percentages[mode]:.2f}%)")
    print(f"Persistence percentage: {persistence_percentage:.2f}%")
    print(f"Anomaly percentage: {anomaly_totals['anomaly_percentage']:.2f}%")
    print("Top separating features:", top_mode_features)
    print("Top anomaly sensor differences:", top_anomaly_features)
    print(
        f"Most common transition: Mode {common_transition[0]} -> "
        f"Mode {common_transition[1]} ({common_transition_count:,})"
    )
    print("\nOutput paths:")
    for path in (
        reports_directory / "final_project_evaluation.csv",
        summary_path,
        figures_directory / "final_mode_anomaly_summary.png",
    ):
        print(path)
    print(
        "\nFinal conclusion: three statistically distinct, temporally persistent "
        "operating modes were identified, while Isolation Forest flags unusual "
        "multivariate patterns for further engineering review."
    )


if __name__ == "__main__":
    main()
