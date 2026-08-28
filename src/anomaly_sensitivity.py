"""Assess Isolation Forest anomaly sensitivity to contamination settings."""

from pathlib import Path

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
CONTAMINATIONS = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
RANDOM_STATE = 42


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
    modes = sorted(data["operating_mode"].dropna().unique().tolist())
    if modes != MODES:
        raise ValueError(f"Expected operating modes {MODES}, found {modes}")

    imputer = SimpleImputer(strategy="median")
    imputed_features = imputer.fit_transform(data[FEATURES])
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(imputed_features)

    rows = []
    for contamination in CONTAMINATIONS:
        model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=RANDOM_STATE,
        )
        labels = model.fit_predict(scaled_features)
        anomaly_mask = labels == -1
        total = len(data)
        anomalous = int(anomaly_mask.sum())
        row = {
            "contamination": contamination,
            "total_observations": total,
            "anomalous_observations": anomalous,
            "normal_observations": total - anomalous,
            "anomaly_percentage": anomalous / total * 100,
        }
        for mode in MODES:
            mode_mask = data["operating_mode"].to_numpy() == mode
            mode_anomalies = int((anomaly_mask & mode_mask).sum())
            mode_total = int(mode_mask.sum())
            row[f"mode_{mode}_anomalies"] = mode_anomalies
            row[f"mode_{mode}_anomaly_percentage"] = mode_anomalies / mode_total * 100
        rows.append(row)
        print(
            f"contamination={contamination:.2f}: overall={row['anomaly_percentage']:.4f}%, "
            + ", ".join(
                f"Mode {mode}={row[f'mode_{mode}_anomaly_percentage']:.4f}%"
                for mode in MODES
            )
        )

    sensitivity = pd.DataFrame(rows)
    sensitivity_path = reports_directory / "anomaly_sensitivity.csv"
    sensitivity.to_csv(sensitivity_path, index=False)

    sns.set_theme(style="whitegrid")
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(
        sensitivity["contamination"],
        sensitivity["anomaly_percentage"],
        marker="o",
        linewidth=2,
    )
    axis.set_title("Overall Anomaly Sensitivity to Contamination")
    axis.set_xlabel("Contamination")
    axis.set_ylabel("Anomaly percentage")
    axis.set_ylim(0, max(sensitivity["anomaly_percentage"]) * 1.15)
    figure.tight_layout()
    _save_figure(figure, figures_directory / "anomaly_sensitivity.png")

    figure, axis = plt.subplots(figsize=(9, 5))
    for mode in MODES:
        axis.plot(
            sensitivity["contamination"],
            sensitivity[f"mode_{mode}_anomaly_percentage"],
            marker="o",
            linewidth=2,
            label=f"Mode {mode}",
        )
    axis.set_title("Anomaly Sensitivity by Operating Mode")
    axis.set_xlabel("Contamination")
    axis.set_ylabel("Anomaly percentage")
    axis.legend(title="Operating mode")
    figure.tight_layout()
    _save_figure(figure, figures_directory / "anomaly_mode_sensitivity.png")

    mode_rates = sensitivity[
        [f"mode_{mode}_anomaly_percentage" for mode in MODES]
    ]
    mode_1_disproportionate = bool(
        (mode_rates["mode_1_anomaly_percentage"] > mode_rates["mode_0_anomaly_percentage"]).all()
        and (mode_rates["mode_1_anomaly_percentage"] > mode_rates["mode_2_anomaly_percentage"]).all()
    )
    mode_2_high = bool((mode_rates["mode_2_anomaly_percentage"] >= 50).all())
    overall_change = (
        sensitivity["anomaly_percentage"].iloc[-1]
        - sensitivity["anomaly_percentage"].iloc[0]
    )
    robust = bool(
        mode_1_disproportionate
        and mode_2_high
        and (sensitivity["anomaly_percentage"].diff().dropna() > 0).all()
    )
    summary_lines = [
        "Anomaly Sensitivity Summary",
        "============================",
        "",
        f"Evaluated contamination values: {', '.join(f'{value:.2f}' for value in CONTAMINATIONS)}.",
        f"Overall anomaly percentage changed by {overall_change:.4f} percentage points "
        f"from the lowest to highest contamination setting.",
        "",
        "Anomaly percentages by contamination and operating mode:",
        sensitivity.to_string(index=False),
        "",
        f"Mode 1 remains disproportionately anomalous across all settings: "
        f"{'yes' if mode_1_disproportionate else 'no'}.",
        f"Mode 2 remains highly anomalous (at least 50% at every setting): "
        f"{'yes' if mode_2_high else 'no'}.",
        f"Overall anomaly conclusions are {'robust across the tested settings' if robust else 'sensitive to the contamination setting'}.",
        "",
        "An anomaly represents an unusual multivariate sensor pattern. These "
        "results do not establish that an observation represents a failure.",
    ]
    summary_path = reports_directory / "anomaly_sensitivity_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("\nOutput paths:")
    for path in (
        sensitivity_path,
        figures_directory / "anomaly_sensitivity.png",
        figures_directory / "anomaly_mode_sensitivity.png",
        summary_path,
    ):
        print(path)


if __name__ == "__main__":
    main()
