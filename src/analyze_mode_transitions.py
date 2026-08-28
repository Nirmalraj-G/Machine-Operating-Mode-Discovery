"""Analyze temporal transitions and persistence of discovered machine modes."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


MODES = [0, 1, 2]


def _save_figure(figure: plt.Figure, path: Path) -> None:
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Generated figure: {path}")


def _write_summary(
    path: Path,
    chronological_data: pd.DataFrame,
    transition_counts: pd.DataFrame,
    transition_probabilities: pd.DataFrame,
    rare_transitions: pd.DataFrame,
    duration_summary: pd.DataFrame,
    total_transitions: int,
    same_mode: int,
    mode_changes: int,
    most_common_transition: tuple[int, int, int],
    most_persistent_mode: int,
) -> None:
    persistence = same_mode / total_transitions * 100
    transition_rate = mode_changes / total_transitions * 100
    lines = [
        "Mode Transition Summary",
        "=======================",
        "",
        f"Total chronological observations analyzed: {len(chronological_data):,}",
        f"Time range: {chronological_data['timestamp'].min()} to "
        f"{chronological_data['timestamp'].max()}",
        f"Total mode transitions: {total_transitions:,}",
        f"Persistence percentage: {persistence:.4f}%",
        f"Transition percentage: {transition_rate:.4f}%",
        "",
        "Transition counts:",
        transition_counts.to_string(index=False),
        "",
        "Transition probabilities:",
        transition_probabilities.to_string(index=False),
        "",
        "Rare transitions (less than 1% of all transitions):",
        rare_transitions.to_string(index=False)
        if not rare_transitions.empty
        else "None found.",
        "",
        "Mode-duration statistics (minutes):",
        duration_summary.to_string(index=False),
        "",
        f"Most common mode transition: Mode {most_common_transition[0]} -> "
        f"Mode {most_common_transition[1]} ({most_common_transition[2]:,} occurrences).",
        f"Most persistent mode: Mode {most_persistent_mode}.",
        "",
        "Modes are reported numerically and are not assigned semantic operational "
        "names at this stage.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated report: {path}")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    input_path = project_root / "data" / "machine_clustered_data.csv"
    reports_directory = project_root / "reports"
    figures_directory = reports_directory / "figures"
    reports_directory.mkdir(parents=True, exist_ok=True)
    figures_directory.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(input_path, parse_dates=["timestamp"])
    required_columns = ["timestamp", "operating_mode"]
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(f"Required columns are missing: {missing_columns}")

    chronological_data = data[required_columns].sort_values("timestamp").reset_index(
        drop=True
    )
    if chronological_data["operating_mode"].isna().any():
        raise ValueError("operating_mode contains missing values.")
    found_modes = sorted(chronological_data["operating_mode"].unique().tolist())
    if found_modes != MODES:
        raise ValueError(f"Expected modes {MODES}, found {found_modes}")

    mode_sequence = chronological_data["operating_mode"]
    from_modes = mode_sequence.iloc[:-1].to_numpy()
    to_modes = mode_sequence.iloc[1:].to_numpy()
    transition_frame = pd.DataFrame({"from_mode": from_modes, "to_mode": to_modes})
    transition_counts = (
        transition_frame.value_counts()
        .rename("transition_count")
        .reset_index()
    )
    all_transitions = pd.MultiIndex.from_product(
        [MODES, MODES], names=["from_mode", "to_mode"]
    ).to_frame(index=False)
    transition_counts = all_transitions.merge(
        transition_counts,
        on=["from_mode", "to_mode"],
        how="left",
    )
    transition_counts["transition_count"] = (
        transition_counts["transition_count"].fillna(0).astype(int)
    )
    transition_counts.to_csv(
        reports_directory / "mode_transition_counts.csv", index=False
    )

    row_totals = transition_counts.groupby("from_mode")["transition_count"].transform(
        "sum"
    )
    transition_probabilities = transition_counts.assign(
        probability=transition_counts["transition_count"] / row_totals
    )
    transition_probabilities = transition_probabilities.pivot(
        index="from_mode", columns="to_mode", values="probability"
    ).reindex(index=MODES, columns=MODES, fill_value=0)
    transition_probabilities.columns = [f"to_{mode}" for mode in MODES]
    transition_probabilities = transition_probabilities.reset_index()
    transition_probabilities.to_csv(
        reports_directory / "mode_transition_probabilities.csv", index=False
    )

    total_transitions = len(transition_frame)
    same_mode = int((from_modes == to_modes).sum())
    mode_changes = total_transitions - same_mode

    run_starts = mode_sequence.ne(mode_sequence.shift()).fillna(True)
    run_ids = run_starts.cumsum()
    runs = (
        chronological_data.assign(run_id=run_ids)
        .groupby("run_id", sort=True)
        .agg(
            operating_mode=("operating_mode", "first"),
            start_timestamp=("timestamp", "first"),
            end_timestamp=("timestamp", "last"),
            number_of_observations=("operating_mode", "size"),
        )
        .reset_index(drop=True)
    )
    runs["duration_minutes"] = (
        (runs["end_timestamp"] - runs["start_timestamp"]).dt.total_seconds() / 60 + 1
    )
    runs.to_csv(reports_directory / "mode_runs.csv", index=False)

    duration_summary = (
        runs.groupby("operating_mode")["duration_minutes"]
        .agg(["count", "mean", "median", "min", "max", "std"])
        .reindex(MODES)
        .reset_index()
    )
    duration_summary.to_csv(
        reports_directory / "mode_duration_summary.csv", index=False
    )

    rare_threshold = total_transitions * 0.01
    rare_transitions = transition_counts[
        transition_counts["transition_count"] < rare_threshold
    ].copy()
    rare_transitions["percentage_of_transitions"] = (
        rare_transitions["transition_count"] / total_transitions * 100
    )
    rare_transitions.to_csv(
        reports_directory / "rare_mode_transitions.csv", index=False
    )

    transition_probability_matrix = transition_probabilities.set_index("from_mode")
    figure, axis = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        transition_probability_matrix,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        ax=axis,
    )
    axis.set_title("Mode Transition Probability")
    axis.set_xlabel("Destination mode")
    axis.set_ylabel("Starting mode")
    figure.tight_layout()
    _save_figure(figure, figures_directory / "mode_transition_heatmap.png")

    timeline = (
        chronological_data.set_index("timestamp")["operating_mode"]
        .resample("6h")
        .agg(lambda values: values.mode().iloc[0])
    )
    figure, axis = plt.subplots(figsize=(14, 5))
    axis.step(timeline.index, timeline.values, where="post", linewidth=0.8)
    axis.set_title("Operating Mode Timeline (6-Hour Dominant Mode)")
    axis.set_xlabel("Timestamp")
    axis.set_ylabel("Operating mode")
    axis.set_yticks(MODES)
    axis.grid(alpha=0.3)
    figure.tight_layout()
    _save_figure(figure, figures_directory / "operating_mode_timeline.png")

    figure, axis = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=runs, x="operating_mode", y="duration_minutes", ax=axis)
    axis.set_title("Distribution of Consecutive Mode Durations")
    axis.set_xlabel("Operating mode")
    axis.set_ylabel("Duration (minutes)")
    figure.tight_layout()
    _save_figure(figure, figures_directory / "mode_duration_distribution.png")

    most_common_row = transition_counts.loc[
        transition_counts["transition_count"].idxmax()
    ]
    most_common_transition = (
        int(most_common_row["from_mode"]),
        int(most_common_row["to_mode"]),
        int(most_common_row["transition_count"]),
    )
    persistent_mode_row = duration_summary.loc[
        duration_summary["mean"].idxmax()
    ]
    most_persistent_mode = int(persistent_mode_row["operating_mode"])
    summary_path = reports_directory / "mode_transition_summary.txt"
    _write_summary(
        summary_path,
        chronological_data,
        transition_counts,
        transition_probabilities,
        rare_transitions,
        duration_summary,
        total_transitions,
        same_mode,
        mode_changes,
        most_common_transition,
        most_persistent_mode,
    )

    print("\nChronological data range:", chronological_data["timestamp"].min(), "to", chronological_data["timestamp"].max())
    print("Number of observations:", len(chronological_data))
    print("Number of transitions:", total_transitions)
    print("Persistence percentage:", f"{same_mode / total_transitions * 100:.4f}%")
    print("Transition percentage:", f"{mode_changes / total_transitions * 100:.4f}%")
    print("\nTransition matrix:")
    print(transition_probabilities.to_string(index=False))
    print(
        f"\nMost common transition: Mode {most_common_transition[0]} -> "
        f"Mode {most_common_transition[1]} ({most_common_transition[2]:,})"
    )
    print("\nRare transitions:")
    print(rare_transitions.to_string(index=False) if not rare_transitions.empty else "None found.")
    print("\nDuration summary:")
    print(duration_summary.to_string(index=False))
    print("\nOutput paths:")
    for path in (
        reports_directory / "mode_transition_counts.csv",
        reports_directory / "mode_transition_probabilities.csv",
        reports_directory / "mode_runs.csv",
        reports_directory / "mode_duration_summary.csv",
        reports_directory / "rare_mode_transitions.csv",
        figures_directory / "operating_mode_timeline.png",
        figures_directory / "mode_transition_heatmap.png",
        figures_directory / "mode_duration_distribution.png",
        summary_path,
    ):
        print(path)


if __name__ == "__main__":
    main()
