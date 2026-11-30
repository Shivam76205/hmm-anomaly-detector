"""Gaussian HMM fitting, model selection, and sliding-window scoring."""
from __future__ import annotations

import numpy as np
from hmmlearn.hmm import GaussianHMM


def _fit_model(sequences: list[np.ndarray], states: int, seed: int) -> GaussianHMM:
    lengths = [len(x) for x in sequences]
    model = GaussianHMM(n_components=states, covariance_type="diag", n_iter=250,
                        tol=1e-3, random_state=seed, min_covar=1e-3,
                        transmat_prior=1.05, startprob_prior=1.05)
    model.fit(np.concatenate(sequences), lengths)
    return model


def select_model(sequences: list[np.ndarray], candidates=(2, 3, 4, 5), seed: int = 42):
    """Select the lowest BIC among candidates fitted on normal sequences."""
    n_obs, n_features = sum(len(x) for x in sequences), sequences[0].shape[1]
    records = []
    best_model = None
    for states in candidates:
        model = _fit_model(sequences, states, seed)
        log_likelihood = sum(model.score(x) for x in sequences)
        # Means and diagonal variances: 2*K*D; initial probs K-1;
        # transition matrix K*(K-1). This is the parameter count for BIC.
        parameters = 2 * states * n_features + (states - 1) + states * (states - 1)
        bic = -2 * log_likelihood + parameters * np.log(n_obs)
        records.append({"states": states, "log_likelihood": float(log_likelihood),
                        "parameters": parameters, "bic": float(bic)})
        if best_model is None or bic < min(r["bic"] for r in records[:-1]):
            best_model = model
    chosen = min(records, key=lambda row: row["bic"])
    return best_model, records, chosen["states"]


def window_log_likelihoods(model: GaussianHMM, stream: np.ndarray,
                           window_size: int = 64, step: int = 8):
    """Score fixed windows as mean log likelihood per observation."""
    starts = np.arange(0, len(stream) - window_size + 1, step, dtype=int)
    scores = np.array([model.score(stream[s:s + window_size]) / window_size for s in starts])
    return starts, scores


def calibrate_threshold(model: GaussianHMM, sequences: list[np.ndarray],
                        window_size: int = 64, step: int = 8,
                        percentile: float = 1.0) -> tuple[float, np.ndarray]:
    """Calibrate a lower-tail threshold using normal training windows only."""
    scores = []
    for sequence in sequences:
        _, values = window_log_likelihoods(model, sequence, window_size, step)
        scores.extend(values.tolist())
    all_scores = np.asarray(scores)
    return float(np.percentile(all_scores, percentile)), all_scores


def score_stream(model: GaussianHMM, stream: np.ndarray, threshold: float,
                 window_size: int = 64, step: int = 8):
    starts, scores = window_log_likelihoods(model, stream, window_size, step)
    anomalous_windows = scores < threshold
    # Convert overlapping window decisions into a point-level mask for plotting/evaluation.
    point_mask = np.zeros(len(stream), dtype=bool)
    for start in starts[anomalous_windows]:
        point_mask[start:start + window_size] = True
    return starts, scores, anomalous_windows, point_mask

