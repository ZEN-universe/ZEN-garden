import numpy as np

from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.carrier.annual_export_quantity import (
    AnnualExportQuantity,
)
from zen_garden.model.component.parameter.carrier.availability_export_yearly import (
    AvailabilityExportYearly,
)
from zen_garden.model.component.set.energy_system import SetCarriers, SetNodes, SetYears
from zen_garden.model.model_view import ModelViewProtocol


class AvailabilityExportYearlyConstraint(GenericConstraint):
    """Limit annual exports to their carrier- and node-specific availability."""

    name = "constraint_availability_export_yearly"
    indices = (SetCarriers, SetNodes, SetYears)
    formulation = (
        r"\sym{annual_export_quantity} \le \sym{availability_export_yearly}"
        r" \quad \text{if } \sym{availability_export_yearly} < \infty"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        available = m.param(AvailabilityExportYearly)
        mask = available != np.inf
        return m.expr(AnnualExportQuantity).where(mask) <= available.where(mask)
