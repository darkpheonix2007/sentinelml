import numpy as np
import pandas as pd
import pytest

from sentinelml.service import Monitor
from sentinelml.settings import config, load_schema


class ConstantModel:
    def predict_proba(self, frame):
        return np.tile([.5, .5], (len(frame), 1))


@pytest.mark.parametrize("schema_name,shifted_feature", [
    ("credit", "LIMIT_BAL"), ("acs", "AGEP")])
def test_both_schemas_use_monitor_ingest_and_carry_persistence(schema_name, shifted_feature):
    schema = load_schema(schema_name)
    reference = pd.DataFrame({name: [1] * 300 for name in schema["features"]})
    shifted = reference.copy()
    shifted[shifted_feature] = 80
    null = {name: [0.0] * 500 for name in schema["features"]}
    monitor = Monitor.from_stream(ConstantModel(), reference, null, config(),
                                  schema["features"], schema["categorical"])

    first = monitor.ingest(shifted)
    second = monitor.ingest(shifted)

    assert first["labels_available"] is False
    assert first["performance"] is None
    assert first["methods"]["bh"]["flag"] is True
    assert first["methods"]["bh"]["actionable"] is False
    assert first["methods"]["bh"]["adjusted_pvalues"][shifted_feature] <= config()["feature_fdr"]
    assert any(item["severity"] == "warning" for item in first["warnings"])
    assert second["methods"]["bh"]["actionable"] is True
    assert any(item["severity"] == "critical" for item in second["warnings"])
    assert second["methods"]["bh"]["streaks"][shifted_feature] == 2
