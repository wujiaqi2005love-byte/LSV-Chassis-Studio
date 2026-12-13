"""Data provenance tags. Every dataset/record in the project MUST carry one of these.

Only PHYSICAL_TEST may be described as "measured". SYNTHETIC_TRUTH is a perturbed
simulator used to exercise calibration pipelines and must never be reported as test data.
"""
from enum import Enum


class Provenance(str, Enum):
    SIM_L0 = "SIM-L0"                    # closed-form analytical model
    SIM_L1 = "SIM-L1"                    # linear frequency-domain models
    SIM_L2 = "SIM-L2"                    # nonlinear time-domain full-vehicle model (project "HF")
    SIM_L3 = "SIM-L3"                    # external multibody (Chrono/Adams)
    SYNTHETIC_TRUTH = "SYNTHETIC-TRUTH"  # perturbed simulator standing in for tests
    PHYSICAL_TEST = "PHYSICAL-TEST"      # real measurements on hardware

    @property
    def is_measured(self) -> bool:
        return self is Provenance.PHYSICAL_TEST
