# Pre-unification monitor paths and decisions

The credit API calls `service.Monitor.ingest`, which validates a credit schema, scores one batch via `monitoring.inspect_batch`, predicts with the saved model, reads the previous feature streak from SQLite, emits feature/quality/prediction warnings, and stores the report and per-record probabilities. Labels arrive later through `Monitor.label`; only complete eligible labels trigger the bootstrap degradation screen.

The ACS benchmark calls `acs_validation.evaluate_stream`, which iterates disjoint in-memory batches, calculates the same feature scores and empirical p-values, evaluates BH/Bonferroni/BY and an experimental override, keeps one streak dictionary per method, predicts, then immediately runs metrics and the degradation screen because offline labels are already available. It writes aggregate CSV/JSON, not SQLite/API records. Its feature schema and model differ from credit.

Decisions for the refactor:

1. A shared monitor must own scoring, correction and persistence for each configured method. The caller must not maintain a duplicate streak loop.
2. Schema/feature-type settings, calibrated null scores, FDR q and persistence are constructor inputs, not credit globals. Credit-specific validation and warnings stay in the credit adapter until separately generalized.
3. `labels=None` must not imply measured performance or degradation. The ACS runner may provide labels immediately; the credit store may provide them later.
4. ACS benchmark CSV/JSON and credit SQLite/API are different persistence adapters. Storage/API unification is optional and must not be claimed merely because the scoring path is shared.
5. The current credit report also marks `drift_alert` when the flagged-feature *fraction* exceeds a configured threshold, even before a per-feature critical alert. ACS counts only persistence/override as actionable. Both outputs must preserve their current definitions until an explicit measured change is approved.
