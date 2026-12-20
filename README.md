# SentinelML

[![CI](https://github.com/darkpheonix2007/sentinelml/actions/workflows/tests.yml/badge.svg)](https://github.com/darkpheonix2007/sentinelml/actions/workflows/tests.yml)

SentinelML monitors tabular classifiers for changed inputs and checks measured performance when labels arrive.

The finding: a 2014-trained ACSIncome monitor alerted on **77/78** California 2018 batches. Removing occupation codes from every year, then retraining and recalibrating, reduced that to **0/78** while mean F1 moved from 0.719 to 0.714. The occupation ablation was post-hoc; a Census codebook change is a major confound, not proof that the model failed. [See the evidence.](reports/acs_validation.md)

![SentinelML dashboard overview](reports/dashboard.png)

With Python 3.11 or 3.12 and `pip install -e ".[dev]"`, run:

```powershell
python -m sentinelml.data.download
python -m sentinelml.cli train
python -m streamlit run app/dashboard.py
```

The first run needs an internet connection for the UCI dataset. Run `python -m sentinelml.cli demo` to add five sample batches. The dashboard URL is usually `http://localhost:8501`. No GPU is needed.

## How it works

1. Verify the UCI credit archive by SHA-256 and split rows into training, validation, reference, calibration, simulation and untouched final-evaluation partitions.
2. Fit Logistic Regression and Random Forest pipelines; choose by validation F1. The separate ACSIncome benchmark fits XGBoost on 2014 California data.
3. Calibrate ordinary feature-score variation on held-out rows. Numerical features use PSI; categorical features use Jensen–Shannon divergence.
4. For each batch, `Monitor.ingest` calculates empirical p-values, corrects across features and carries consecutive-feature flag state. Credit and ACS use configured schemas.
5. Flagged features produce warnings; two consecutive flags normally make an actionable alert. The strong single-batch override is experimental and off in the live credit monitor.
6. Credit-specific quality checks and predictions are stored in SQLite and exposed through FastAPI. ACS remains an offline CSV/JSON runner, not a second API deployment.
7. When complete credit labels arrive, calculate metrics and a bootstrap degradation screen. Missing or partial labels do not establish whole-batch performance.
8. Compare a retrained candidate with the current model on identical evaluation rows; promotion requires explicit checks and manual approval.

## Results

| Check | Observation | Detail |
|---|---|---|
| ACS California 2018, nine features | 77/78 actionable batches | [ACS validation](reports/acs_validation.md) |
| ACS California 2018, occupation excluded and refitted | 0/78 actionable batches; mean F1 0.714 vs 0.719 | [ACS validation](reports/acs_validation.md) |
| ACS 2014 stable stream at full density, 250-row batches | 18/147 BH flags; 2/147 actionable | [Separate stable check](reports/acs_stable_rate_250.md) |
| Credit synthetic stable stream, 500-row batches, 5,000 null draws | 79/500 BH flags; 3/500 actionable after persistence | [Credit experiments](reports/credit_experiments.md) |

The 250-row ACS check is a different operating point from the 500-row study. The credit stream reuses rows from a small simulation pool. Do not pool these rates or call them live false-alert probabilities. The credit report also shows weak-shift and event-duration sweeps, a Bonferroni/BY comparison, and the cost of two-batch persistence.

## Run the optional parts

Install `pip install -e ".[acs]"` to run the offline Census benchmark. Its files are large and are ignored by Git. For a small check after downloading 2014 and 2015 California data, use `python -m sentinelml.acs_validation --download --years 2015 --density 0.2 --max-batches 8 --calibration-draws 500`. The 250-row stable check is `python -m sentinelml.acs_stable_rate` after the full 2014 California file is available.

Start the credit API with `python -m uvicorn app.api:app --host 127.0.0.1 --port 8000`, then open `http://127.0.0.1:8000/docs`. Run tests with `python -m pytest -q`. To containerize the dashboard, run `docker build -t sentinelml .` and mount your locally trained `artifacts/` into `/app/artifacts` when starting the image.

## Design boundaries

Credit and ACS share `Monitor.ingest` for calibrated feature scoring and persistence, but not storage or API. Credit uses SQLite with delayed labels; ACS supplies offline labels and writes per-stream reports. Credit has extra quality warnings and an aggregate drift flag, so the two settings do not have identical alert semantics. Feature schemas live in `configs/`.

To read the credit path, start at the [API](app/api.py) or [dashboard](app/dashboard.py), then follow [Monitor.ingest](src/sentinelml/service.py) through `inspect_batch` and `score_and_advance` in [monitoring.py](src/sentinelml/monitoring.py), and finally to [SQLite storage](src/sentinelml/storage.py). The [ACS runner](src/sentinelml/acs_validation.py) calls `Monitor.ingest` in stream mode, which uses `score_and_advance` directly; it does not use credit-specific `inspect_batch` or SQLite.

## Limitations

This is a research prototype, not a credit-decision or employment service. Drift alone cannot establish model degradation. Credit shifts are synthetic, reuse rows, retain historical labels after feature changes, and have no real production timeline. ACS has occupation-code changes, survey-sampling differences and a nominal income threshold that changes meaning over time; the occupation ablation was prompted by the observed alert flood. The bootstrap degradation screen compares against a fixed validation estimate without its uncertainty. There is no production authentication, load test, subgroup fairness audit or deployment guarantee. Do not use these models to make decisions about people.

Code is available under the [MIT License](LICENSE).
