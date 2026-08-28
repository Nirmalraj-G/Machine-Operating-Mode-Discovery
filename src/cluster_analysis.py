"""Discover machine operating modes with reproducible K-Means clustering."""

from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


CLUSTERING_FEATURES = [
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
K_VALUES = range(2, 9)
RANDOM_STATE = 42
SILHOUETTE_SAMPLE_SIZE = 10_000


def _save_pickle(value: object, path: Path) -> None:
    with path.open("wb") as file:
        pickle.dump(value, file)


def _save_evaluation_figures(
    evaluation: pd.DataFrame, figures_directory: Path
) -> None:
    elbow_figure, elbow_axis = plt.subplots(figsize=(8, 5))
    elbow_axis.plot(
        evaluation["n_clusters"],
        evaluation["inertia"],
        marker="o",
        linewidth=2,
    )
    elbow_axis.set_title("K-Means Elbow Curve")
    elbow_axis.set_xlabel("Number of clusters")
    elbow_axis.set_ylabel("Inertia")
    elbow_axis.grid(alpha=0.3)
    elbow_figure.tight_layout()
    elbow_figure.savefig(
        figures_directory / "kmeans_elbow_curve.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(elbow_figure)

    silhouette_figure, silhouette_axis = plt.subplots(figsize=(8, 5))
    silhouette_axis.plot(
        evaluation["n_clusters"],
        evaluation["silhouette_score"],
        marker="o",
        linewidth=2,
        color="darkorange",
    )
    silhouette_axis.set_title("K-Means Silhouette Scores")
    silhouette_axis.set_xlabel("Number of clusters")
    silhouette_axis.set_ylabel("Silhouette score")
    silhouette_axis.grid(alpha=0.3)
    silhouette_figure.tight_layout()
    silhouette_figure.savefig(
        figures_directory / "silhouette_scores.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(silhouette_figure)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    input_path = project_root / "data" / "machine_clustering_data.csv"
    clustered_output_path = project_root / "data" / "machine_clustered_data.csv"
    evaluation_path = project_root / "reports" / "clustering_evaluation.csv"
    distribution_path = project_root / "reports" / "operating_mode_distribution.csv"
    figures_directory = project_root / "reports" / "figures"
    models_directory = project_root / "models"
    evaluation_path.parent.mkdir(parents=True, exist_ok=True)
    figures_directory.mkdir(parents=True, exist_ok=True)
    models_directory.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(input_path, parse_dates=["timestamp"])
    missing_features = [
        column for column in CLUSTERING_FEATURES if column not in data.columns
    ]
    if missing_features:
        raise ValueError(f"Required clustering columns are missing: {missing_features}")

    features = data[CLUSTERING_FEATURES]
    if features.isna().any().any():
        raise ValueError("Clustering features contain missing values.")

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    scaler_path = models_directory / "clustering_scaler.pkl"
    _save_pickle(scaler, scaler_path)

    print("Input dataset shape:", data.shape)
    print("Selected clustering features:", CLUSTERING_FEATURES)
    print("Scaling confirmation: StandardScaler fitted to selected features.")

    evaluation_rows = []
    silhouette_sample = min(SILHOUETTE_SAMPLE_SIZE, len(scaled_features))
    sample_indices = pd.Series(range(len(scaled_features))).sample(
        n=silhouette_sample, random_state=RANDOM_STATE
    ).to_numpy()
    for n_clusters in K_VALUES:
        model = KMeans(
            n_clusters=n_clusters,
            random_state=RANDOM_STATE,
            n_init=10,
        )
        labels = model.fit_predict(scaled_features)
        score = silhouette_score(
            scaled_features[sample_indices],
            labels[sample_indices],
        )
        evaluation_rows.append(
            {
                "n_clusters": n_clusters,
                "inertia": model.inertia_,
                "silhouette_score": score,
            }
        )
        print(
            f"k={n_clusters}: inertia={model.inertia_:.6f}, "
            f"silhouette_score={score:.6f}"
        )

    evaluation = pd.DataFrame(evaluation_rows)
    evaluation.to_csv(evaluation_path, index=False)
    _save_evaluation_figures(evaluation, figures_directory)

    best_row = evaluation.loc[evaluation["silhouette_score"].idxmax()]
    best_k = int(best_row["n_clusters"])
    best_silhouette = float(best_row["silhouette_score"])
    final_model = KMeans(
        n_clusters=best_k,
        random_state=RANDOM_STATE,
        n_init=10,
    )
    data["operating_mode"] = final_model.fit_predict(scaled_features)
    model_path = models_directory / "kmeans_operating_modes.pkl"
    _save_pickle(final_model, model_path)
    data.to_csv(clustered_output_path, index=False)

    distribution = (
        data["operating_mode"]
        .value_counts()
        .sort_index()
        .rename_axis("operating_mode")
        .reset_index(name="observation_count")
    )
    distribution["percentage"] = (
        distribution["observation_count"] / len(data) * 100
    ).round(4)
    distribution.to_csv(distribution_path, index=False)

    print("\nSelected best k:", best_k)
    print("Best silhouette score:", f"{best_silhouette:.6f}")
    print("\nFinal operating-mode distribution:")
    print(distribution.to_string(index=False))
    print("\nOutput paths:")
    for path in (
        evaluation_path,
        figures_directory / "kmeans_elbow_curve.png",
        figures_directory / "silhouette_scores.png",
        clustered_output_path,
        scaler_path,
        model_path,
        distribution_path,
    ):
        print(path)


if __name__ == "__main__":
    main()
