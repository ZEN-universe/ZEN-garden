from zen_garden.elements.carrier.parameters.availability_export import (
    AvailabilityExport,
)
from zen_garden.elements.carrier.variables.flow_export import FlowExport
from zen_garden.model.component_types.constraint import GenericConstraint


class AvailabilityExportConstraint(GenericConstraint):
    """Limit hourly exports to their node- and time-specific availability."""

    name = "constraint_availability_export"
    indices = (
        "set_carriers",
        "set_nodes",
        "set_years",
        "set_representative_hours",
    )
    formulation = r"\sym{flow_export} \le \sym{availability_export}"

    @staticmethod
    def define(m):
        return m.var(FlowExport) <= m.param(AvailabilityExport)
