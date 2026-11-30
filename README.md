# HMM Machine Sensor Anomaly Detector

A complete, reproducible demonstration of anomaly detection with a Gaussian Hidden Markov Model. The project generates its own **simulated** machine sensor readings; it does not use or claim to represent real-world sensor data.

## What it does

1. Generates multiple normal training sequences from a simulated machine with three persistent operating regimes (idle, steady load, and high load).
2. Fits `hmmlearn.GaussianHMM` models with 2, 3, 4, and 5 hidden states. It selects the model with the lowest Bayesian Information Criterion (BIC), computed from total training sequence log likelihood and the model's parameter count. The candidate comparison is saved to `results/metrics.json`. The regime simulation has three underlying states, while BIC lets the observed data select model complexity rather than hard-coding that answer.
3. Sets the anomaly threshold to the 1st percentile of mean per-observation log likelihoods from overlapping windows in normal training sequences. Lower scores are more unusual. The test labels are not used to fit the model or calibrate this threshold.
4. Scores a continuous test stream with overlapping sliding windows, marks windows below the threshold, and maps those detections back to time steps.
5. Evaluates point-level predictions against the known injected anomaly labels and reports precision, recall, F1, and a 2x2 confusion matrix.

The generated test stream contains three simulated fault episodes: an overheating/pressure shift, a vibration burst, and a multi-sensor drift. The fixed random seed makes data, fitting, and outputs repeatable on the same dependency versions.

## Requirements

- Windows 10/11
- Python 3.10 or newer
- VS Code with the Microsoft Python extension

## Setup in VS Code (Windows)

Open this project folder in VS Code. In the integrated PowerShell terminal, create and activate a virtual environment, then install dependencies:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt instead:

```bat
py -3 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

In VS Code, select the `.venv` interpreter (`Ctrl+Shift+P` → **Python: Select Interpreter**). Run the project from the project root:

```powershell
python -m src.main
```

You can also run it from the VS Code Run Python File action while `src/main.py` is open. Optional settings:

```powershell
python -m src.main --seed 42 --window-size 64 --step 8 --threshold-percentile 1 --output-dir results
```

`--step` controls how far the window advances each score. Smaller values increase overlap and can improve temporal coverage at the cost of runtime. The percentile controls the false-alarm sensitivity: a lower training percentile generally makes the detector less likely to flag a normal window.

## Outputs

The run creates these files in `results/`:

- `anomaly_detection.png` — each sensor trace with injected and detected regions overlaid.
- `metrics.json` — chosen state count, full BIC comparison, threshold settings, and evaluation metrics.
- `test_predictions.csv` — sensor values and true/detected labels at every time step.
- `window_scores.csv` — one mean log likelihood and flag per scored window.

The generated values are created at runtime and are not committed to the repository. `data/` is reserved for optional local data and ignored by Git.

## Project layout

```text
src/
  data_generation.py  # reproducible normal training data and labeled test stream
  model.py            # HMM fitting, BIC selection, thresholding, window scoring
  evaluation.py       # precision, recall, F1, confusion matrix
  visualization.py    # plot and JSON output
  main.py             # command-line entry point and pipeline orchestration
requirements.txt
```

## Notes and limitations

This is a teaching example on synthetic data. BIC is an approximate model-selection criterion, and the selected hidden-state count can vary if the simulation or candidate range changes. A single lower-tail likelihood threshold is a simple baseline; deployment would need validation on representative normal data, careful alert aggregation, drift monitoring, and operational cost analysis. Overlapping-window detections may extend slightly beyond the injected fault boundaries.

