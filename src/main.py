"""Run the complete synthetic HMM anomaly detection demonstration."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

try:  # Support both `python -m src.main` and direct script execution in VS Code.
    from .data_generation import FEATURE_NAMES, generate_data
    from .evaluation import evaluate
    from .model import calibrate_threshold, score_stream, select_model
    from .visualization import plot_results, write_json
except ImportError:
    from data_generation import FEATURE_NAMES, generate_data
    from evaluation import evaluate
    from model import calibrate_threshold, score_stream, select_model
    from visualization import plot_results, write_json


def run(output_dir: Path, seed: int = 42, window_size: int = 64, step: int = 8,
        threshold_percentile: float = 1.0):
    output_dir.mkdir(parents=True, exist_ok=True)
    data = generate_data(seed=seed)
    model, selection, chosen_states = select_model(data.train_sequences, seed=seed)
    threshold, train_scores = calibrate_threshold(model, data.train_sequences, window_size,
                                                   step, threshold_percentile)
    starts, scores, window_flags, point_flags = score_stream(
        model, data.test_stream, threshold, window_size, step)
    metrics = evaluate(data.anomaly_labels, point_flags.astype(int))

    frame = pd.DataFrame(data.test_stream, columns=FEATURE_NAMES)
    frame.insert(0, "time_step", np.arange(len(frame)))
    frame["true_anomaly"] = data.anomaly_labels
    frame["detected_anomaly"] = point_flags.astype(int)
    frame.to_csv(output_dir / "test_predictions.csv", index=False)
    pd.DataFrame({"window_start": starts, "mean_log_likelihood": scores,
                  "is_anomaly": window_flags}).to_csv(output_dir / "window_scores.csv", index=False)
    summary = {"data_note": "All measurements are simulated; no real-world sensor data is used.",
               "seed": seed, "chosen_hidden_states": int(chosen_states),
               "model_selection": selection, "window_size": window_size, "step": step,
               "threshold_percentile": threshold_percentile, "threshold": threshold,
               "training_window_score_count": int(len(train_scores)), "metrics": metrics}
    write_json(summary, output_dir / "metrics.json")
    plot_results(data.test_stream, data.anomaly_labels, point_flags, FEATURE_NAMES,
                 output_dir / "anomaly_detection.png")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"),
                        help="Directory for plots, metrics, and predictions (default: results).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window-size", type=int, default=64)
    parser.add_argument("--step", type=int, default=8)
    parser.add_argument("--threshold-percentile", type=float, default=1.0)
    args = parser.parse_args()
    summary = run(args.output_dir, args.seed, args.window_size, args.step,
                  args.threshold_percentile)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
