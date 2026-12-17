from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.parameter.carrier.availability_import import (
    AvailabilityImport,
)
from zen_garden.model.component.set.energy_system import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.variable.carrier.flow_import import FlowImport
from zen_garden.model.model_view import ModelViewProtocol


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
    def define(m: ModelViewProtocol):
        return m.var(FlowImport) <= m.param(AvailabilityImport)
