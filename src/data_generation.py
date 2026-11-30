"""Reproducible synthetic machine sensor data generation."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

FEATURE_NAMES = ("temperature", "vibration", "pressure")


@dataclass
class GeneratedData:
    train_sequences: list[np.ndarray]
    test_stream: np.ndarray
    anomaly_labels: np.ndarray


def _normal_sequence(rng: np.random.Generator, length: int) -> np.ndarray:
    # Three operating regimes: idle, steady load, and high load. State persistence
    # creates temporal structure for the HMM to learn.
    means = np.array([[48.0, 0.18, 101.0], [66.0, 0.42, 96.0], [78.0, 0.68, 91.0]])
    scales = np.array([[1.8, 0.045, 1.2], [2.3, 0.065, 1.7], [2.7, 0.08, 2.0]])
    transition = np.array([[0.965, 0.030, 0.005], [0.025, 0.950, 0.025], [0.010, 0.045, 0.945]])
    state = int(rng.choice(3))
    rows = np.empty((length, len(FEATURE_NAMES)))
    for t in range(length):
        rows[t] = rng.normal(means[state], scales[state])
        state = int(rng.choice(3, p=transition[state]))
    return rows


def generate_data(seed: int = 42, n_train_sequences: int = 24,
                  train_length: int = 320, test_length: int = 2400) -> GeneratedData:
    """Return synthetic normal training sequences and a labeled test stream."""
    rng = np.random.default_rng(seed)
    train = [_normal_sequence(rng, train_length) for _ in range(n_train_sequences)]
    test = _normal_sequence(rng, test_length)
    labels = np.zeros(test_length, dtype=int)
    # Inject three distinct faults: overheating, vibration burst, and sensor drift.
    for start, end, offset, noise_scale in [
        (520, 590, np.array([18.0, 0.12, -8.0]), 1.0),
        (1120, 1195, np.array([4.0, 0.65, -2.0]), 2.4),
        (1770, 1855, np.array([12.0, 0.35, -14.0]), 1.6),
    ]:
        end = min(end, test_length)
        if start >= test_length:
            continue
        test[start:end] += rng.normal(offset, np.array([1.5, 0.07, 1.2]) * noise_scale,
                                      size=(end - start, 3))
        labels[start:end] = 1
    return GeneratedData(train, test, labels)

