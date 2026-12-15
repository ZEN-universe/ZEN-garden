"""Optional LP fingerprinting for the end-to-end tests (see ``fingerprint.py``).

Nothing happens unless the environment variable ``ZEN_FINGERPRINT_DIR`` is set.
"""

import os

import fingerprint
import pytest


@pytest.fixture(autouse=True)
def _record_fingerprints(monkeypatch):
    """Record the constructed model and the objective value of every solve."""
    if not os.environ.get(fingerprint.ENV_VAR):
        yield
        return

    from zen_garden.model.construction_service import ModelConstructionService
    from zen_garden.workflow.optimization_step import OptimizationStep

    construct_model = ModelConstructionService.construct_model
    solve = OptimizationStep.solve

    def construct_and_record(self):
        construct_model(self)
        fingerprint.record(
            "model", fingerprint.model_fingerprint(self.optimization_model)
        )

    def solve_and_record(self, *args, **kwargs):
        solve(self, *args, **kwargs)
        value = self.optimization_model.lp_model.objective.value
        fingerprint.record(
            "objective",
            {
                "value": None if value is None else float(value),
                "status": str(self.optimization_model.lp_model.termination_condition),
            },
        )

    monkeypatch.setattr(
        ModelConstructionService, "construct_model", construct_and_record
    )
    monkeypatch.setattr(OptimizationStep, "solve", solve_and_record)
    yield
