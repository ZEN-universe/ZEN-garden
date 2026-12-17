from zen_garden.elements.carrier.parameters.availability_import import (
    AvailabilityImport,
)
from zen_garden.elements.carrier.variables.flow_import import FlowImport
from zen_garden.elements.energy_system.sets import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.constraint.constraint import GenericConstraint


class AvailabilityImportConstraint(GenericConstraint):
    """Limit hourly imports to their node- and time-specific availability."""

    name = "constraint_availability_import"
    indices = (
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    formulation = r"\sym{flow_import} \le \sym{availability_import}"

    @staticmethod
    def define(m):
        return m.var(FlowImport) <= m.param(AvailabilityImport)
