# SentinelML release report — 2026-11-04

## Release state

This package reflects the local project after commits `365809d` (retry interrupted UCI downloads safely) and `2a766bd` (document ACS finding and clean-clone verification). Both commits were pushed to `main`; GitHub Actions completed successfully for `2a766bd`. The repository is public. The working tree was clean before this report was added.

SentinelML is a **research prototype for drift monitoring and risk signaling**, not a deployed credit-decision service or a reliable predictor of future model failure. Its scope is **shared drift scoring, evaluated on two datasets**. The UCI credit-default benchmark runs on CPU. The optional Folktables ACSIncome evaluation uses a separate XGBoost model, also on CPU.

## Most important measured finding

In the nine-feature ACSIncome validation, a model trained on California 2014 data produced actionable alerts on **77/78 California 2018 batches**. A post-hoc eight-feature rerun that removed occupation (`OCCP`) from *all* years, then retrained and recalibrated, produced **0/78** alerts. Mean batch F1 was **0.719** versus **0.714**. Census occupation coding changed in 2018, so the original alert flood is substantially confounded by a codebook change; it is not evidence that predictive quality suddenly collapsed. This ablation was prompted by the result and is not an untouched confirmation experiment. California 2021 still alerted on **76/77** batches without occupation, and Texas 2018 on **53/54**. See [acs_validation.md](acs_validation.md) for method, other metrics, and limitations.

The corrected UCI sweep found **79/500** stable batches with pre-persistence BH flags, but **3/500** actionable alerts after two-batch persistence. Those 500 batches reuse rows from a 2,250-row pool; the counts are descriptive, not an independent estimate of production false-alert rate. BH and Bonferroni were similar. The one-batch persistence limitation is explicit, and the strong-single-batch override remains experimental. See [shift_sweep_5000.md](shift_sweep_5000.md).

## Reproducibility and application check

- A separate fresh clone installed with `pip install -e ".[dev]"` under Python 3.11.9 and passed **34/34** tests before the follow-up download change.
- The first UCI transfer ended mid-response; its partial archive was removed. A second attempt downloaded the exact recorded SHA-256. The follow-up implementation now retries transient connection failures up to three times without caching a partial ZIP; checksum mismatch still fails. The modified source passed **35/35** tests, including the retry test.
- The fresh clone completed the README `download`, `train`, and `demo` commands on CPU. The Docker image built and ran. Without mounted artifacts, the dashboard showed its expected setup screen; with the README artifact bind mount, the browser rendered the model version, five demo batches, monitoring charts, and validation metrics.
- The new GitHub Actions workflow run for commit `2a766bd` passed. See [verification.md](verification.md) for environment details and the scope of these checks.

This is a startup and overview-render check, not a full browser journey, security review, or production load test. The original workspace's older `.venv` launcher failed, so the changed-source tests used the fresh clone's working Python environment. Recreate the original virtual environment before using it for local commands.

## Remaining work and limitations

1. Credit and ACS share drift-scoring/configuration pieces, but do **not** pass through one identical `Monitor` and storage/API path. The implementation has not demonstrated a single reusable end-to-end monitoring pipeline across both datasets.
2. ACS has only **14 disjoint** stable 2014 batches at the chosen sampling density, not the 100+ independent stable batches needed for a useful stream-level false-alert estimate.
3. Credit shifts are synthetic, preserve historical labels, and reuse source rows. The credit split is not temporal. ACS is a natural year/state shift but is affected by Census codebooks, survey sampling, and target-definition changes.
4. Promotion remains manual. There is no production authentication, fairness audit, load-test guarantee, automatic retraining scheduler, or real-world deployment validation.
5. The current Streamlit version logs `use_container_width` deprecation warnings; the dashboard still renders. The test suite has one Starlette/httpx deprecation warning.

## Package contents

The release ZIP contains the Git-tracked source, configuration, tests, documentation, reports, examples, CI workflow, and this report under a single `sentinelml/` folder. It excludes `.git/`, `.venv/`, raw/processed datasets, `artifacts/`, `mlruns/`, databases, caches, and prior ZIPs. Run the README setup after extraction; trained models and the UCI dataset are intentionally not bundled.
