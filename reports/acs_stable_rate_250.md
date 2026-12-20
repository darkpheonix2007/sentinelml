# ACS stable stream at 250 rows per batch

Measured on 2014 California ACSIncome-derived data at full (`1.0`) density. The existing stratified partition was frozen: 73,576 training, 18,394 baseline, 27,591 reference, 27,591 calibration, and 36,789 stable rows. The first 36,750 stable rows were split into **147 non-overlapping 250-row batches**. The model was XGBoost on CPU; 1,000 calibration draws were used. This is a different batch-size/model/data-density operating point from the published 500-row, 20%-density ACS validation; its alert rates must not be pooled with that study.

| Rule | Pre-persistence flags | Actionable alerts |
|---|---:|---:|
| BH | 18/147 | 2/147 |
| Bonferroni | 16/147 | 1/147 |
| BY | 6/147 | 0/147 |
| BH + strong-single-batch override | 18/147 | 2/147 |

All 147 batches had enough positive labels for the operational degradation screen. Four screened as degraded without a BH actionable alert; two BH alerts did not have confirmed degradation. These are descriptive counts for a single held-out stream, **not** a production false-alert guarantee or independent population trials. Calibration draws reuse calibration rows, and the same source year underlies fitting, reference, calibration, and the disjoint held-out stream. The detailed per-batch CSV and summary JSON are in ignored `artifacts/acs_stable_rate_250/`. Reproduce with `python -m sentinelml.acs_stable_rate` after installing the ACS extras and downloading the 2014 California file.
