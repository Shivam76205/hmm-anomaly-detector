"""Plots and summary artifact writing."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_results(stream, labels, predictions, feature_names, output: Path):
    fig, axes = plt.subplots(len(feature_names), 1, figsize=(13, 8), sharex=True)
    x = np.arange(len(stream))
    for i, (ax, name) in enumerate(zip(axes, feature_names)):
        ax.plot(x, stream[:, i], color="#24557a", linewidth=0.8, label="sensor reading")
        ax.fill_between(x, stream[:, i].min(), stream[:, i].max(), where=labels.astype(bool),
                        color="#ef8a62", alpha=0.20, label="injected anomaly")
        ax.fill_between(x, stream[:, i].min(), stream[:, i].max(), where=predictions,
                        color="#8c6bb1", alpha=0.18, label="detected anomaly")
        ax.set_ylabel(name)
        ax.grid(alpha=0.2)
    axes[0].legend(loc="upper right", ncol=3, fontsize=8)
    axes[-1].set_xlabel("Time step")
    fig.suptitle("Synthetic machine sensor stream: injected and detected anomalies")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def write_json(data, output: Path):
    output.write_text(json.dumps(data, indent=2), encoding="utf-8")

