"""Disjoint 2014 ACS stable-stream check at a 250-row operating batch size."""

import json

from sentinelml.acs_validation import (CATEGORICAL, FEATURES, TARGET, calibrate_size,
    evaluate_stream, load_acs_year, partition_train_year, summarize_stream,
    xgboost_pipeline)
from sentinelml.modeling import metrics
from sentinelml.settings import ARTIFACTS, save_json


def run():
    # Full density gives about 36,000 disjoint stable rows under the frozen split.
    # At 250 rows/batch this yields 100+ non-overlapping batches. This is a
    # distinct operating point; it must not be compared to 500-row rates.
    batch_size = 250
    x, y, source = load_acs_year(2014, "CA", 1.0, False, FEATURES)
    parts = partition_train_year(x, y)
    model = xgboost_pipeline(FEATURES)
    model.fit(parts["train"][FEATURES], parts["train"][TARGET])
    baseline = metrics(parts["baseline"][TARGET],
                       model.predict_proba(parts["baseline"][FEATURES])[:, 1])
    reference = parts["reference"][FEATURES]
    null = calibrate_size(reference, parts["calibration"][FEATURES], batch_size,
                          1000, features=FEATURES, categorical=CATEGORICAL, seed=42)
    table = evaluate_stream(parts["stable"][FEATURES], parts["stable"][TARGET],
                            model, reference, null, baseline, batch_size, 1000,
                            100, FEATURES)
    if len(table) < 100:
        raise ValueError(f"Only {len(table)} disjoint stable batches; need 100+")
    output = ARTIFACTS / "acs_stable_rate_250"
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "CA_2014_stable_batches.csv", index=False)
    summary = {"purpose": "disjoint stable-stream check, not a live operating guarantee",
               "batch_size": batch_size, "calibration_draws": 1000,
               "source": source, "partition_sizes": {k: len(v) for k, v in parts.items()},
               "stream": summarize_stream(table)}
    save_json(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
