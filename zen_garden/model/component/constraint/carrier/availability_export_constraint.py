from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.parameter.carrier.availability_export import (
    AvailabilityExport,
)
from zen_garden.model.component.set.energy_system import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.variable.carrier.flow_export import FlowExport
from zen_garden.model.model_view import ModelViewProtocol


class AvailabilityExportConstraint(GenericConstraint):
    """Limit hourly exports to their node- and time-specific availability."""

    name = "constraint_availability_export"
    indices = (
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    formulation = r"\sym{flow_export} \le \sym{availability_export}"

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.var(FlowExport) <= m.param(AvailabilityExport)
