import numpy as np

from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.carrier.annual_import_quantity import (
    AnnualImportQuantity,
)
from zen_garden.model.component.parameter.carrier.availability_import_yearly import (
    AvailabilityImportYearly,
)
from zen_garden.model.component.set.energy_system import SetCarriers, SetNodes, SetYears
from zen_garden.model.model_view import ModelViewProtocol


class AvailabilityImportYearlyConstraint(GenericConstraint):
    """Limit annual imports to their carrier- and node-specific availability."""

    name = "constraint_availability_import_yearly"
    indices = (SetCarriers, SetNodes, SetYears)
    formulation = (
        r"\sym{annual_import_quantity} \le \sym{availability_import_yearly}"
        r" \quad \text{if } \sym{availability_import_yearly} < \infty"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        available = m.param(AvailabilityImportYearly)
        mask = available != np.inf
        return m.expr(AnnualImportQuantity).where(mask) <= available.where(mask)
