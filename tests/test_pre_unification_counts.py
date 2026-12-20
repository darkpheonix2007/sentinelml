"""Small, deterministic behavior pins; update only with an explained correction."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sentinelml.acs_validation import CATEGORICAL, FEATURES, evaluate_stream, summarize_stream
from sentinelml.monitoring import inspect_batch


EXPECTED = json.loads((Path(__file__).parent / "fixtures/pre_unification_counts.json").read_text())


def test_credit_persistence_counts_are_pinned(frame, bundle):
    shifted = frame.copy()
    shifted["AGE"] += 50
    first, _ = inspect_batch(bundle, shifted)
    second, _ = inspect_batch(bundle, shifted, first["flag_streaks"])
    actual = {"first_flagged": first["flagged_features"],
              "first_severity": next(a["severity"] for a in first["alerts"] if a.get("feature") == "AGE"),
              "second_flagged": second["flagged_features"],
              "second_severity": next(a["severity"] for a in second["alerts"] if a.get("feature") == "AGE")}
    assert actual == EXPECTED["credit"]


def test_acs_stream_counts_are_pinned():
    class ConstantModel:
        def predict_proba(self, frame):
            return np.tile([.5, .5], (len(frame), 1))

    reference = pd.DataFrame({name: np.full(300, 30 if name == "AGEP" else 1)
                              for name in FEATURES})
    current = pd.DataFrame({name: np.full(400, 80 if name == "AGEP" else 1)
                            for name in FEATURES})
    labels = pd.Series([0, 1] * 200)
    null = {name: [0.0] * 500 for name in FEATURES}
    table = evaluate_stream(current, labels, ConstantModel(), reference, null,
                            {"recall": 0.0, "f1": 0.0}, 100, 4, 42, FEATURES)
    summary = summarize_stream(table)
    actual = {"batches": summary["batches"], "bh_flags": summary["bh"]["flag_batches"],
              "bh_actionable": summary["bh"]["actionable_batches"],
              "bonferroni_actionable": summary["bonferroni"]["actionable_batches"],
              "by_actionable": summary["by"]["actionable_batches"],
              "degradation_screens": summary["degradation_evaluated_batches"],
              "degraded": int(table.degraded.sum())}
    assert actual == EXPECTED["acs"]
