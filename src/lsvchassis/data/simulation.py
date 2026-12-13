"""Versioned normalized L1 design records. No measured records accepted."""
import numpy as np
from lsvchassis.data.provenance import Provenance
from lsvchassis.doe.design import FACTORS
from lsvchassis.metrics import OBJECTIVE_NAMES, CONSTRAINT_NAMES, SCENARIO_PROFILES

VERSION = "lsv.l1.v1"
OUTPUTS = (*OBJECTIVE_NAMES, "CV")


def validate(frame):
    keys = ["platform", "batch", "row"]
    numeric = [*FACTORS, *OUTPUTS, *CONSTRAINT_NAMES]
    cols = keys + ["schema", "provenance", *numeric]
    if frame.empty or frame[cols].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError("Missing or duplicate simulation records")
    if not (frame.schema.eq(VERSION) & frame.provenance.eq(Provenance.SIM_L1.value)
            & frame.platform.isin(SCENARIO_PROFILES)).all():
        raise ValueError("Invalid schema, source or platform")
    x = frame[list(FACTORS)].to_numpy()
    if not np.isfinite(frame[numeric].to_numpy()).all() or (x < 0).any() or (x > 1).any():
        raise ValueError("Invalid numeric values")
    cv = frame[list(CONSTRAINT_NAMES)].clip(lower=0).sum(axis=1)
    if not np.allclose(frame.CV, cv, rtol=1e-10, atol=1e-12):
        raise ValueError("Inconsistent constraint violation")
