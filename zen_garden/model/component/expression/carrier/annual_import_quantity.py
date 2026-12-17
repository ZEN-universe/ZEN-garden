"""Annual imported carrier quantity."""

from zen_garden.elements.carrier.variables.flow_import import FlowImport
from zen_garden.elements.energy_system.parameters.weight_representative_hours import (
    WeightRepresentativeHours,
)
from zen_garden.elements.energy_system.sets import SetCarriers, SetNodes, SetYears
from zen_garden.model.component.expression.expression import GenericExpression


class AnnualImportQuantity(GenericExpression):
    """Weight and sum imported flow over representative hours."""

    name = "annual_import_quantity"
    symbol = r"F^{\mathrm{imp,yr}}"
    unit_category = {"energy_quantity": 1}
    indices = (SetCarriers, SetNodes, SetYears)
    formulation = (
        r"\sum_{\idx{set_representative_hours} \in \set{set_representative_hours}}"
        r" \sym{weight_representative_hours} \, \sym{flow_import}"
    )

    @staticmethod
    def define(m):
        return (m.var(FlowImport) * m.param(WeightRepresentativeHours)).sum(
            "set_representative_hours"
        )
