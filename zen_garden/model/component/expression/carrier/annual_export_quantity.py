"""Annual exported carrier quantity."""

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.energy_system.weight_representative_hours import (  # noqa: E501
    WeightRepresentativeHours,
)
from zen_garden.model.component.set.energy_system import SetCarriers, SetNodes, SetYears
from zen_garden.model.component.variable.carrier.flow_export import FlowExport
from zen_garden.model.model_view import ModelViewProtocol


class AnnualExportQuantity(GenericExpression):
    """Weight and sum exported flow over representative hours."""

    name = "annual_export_quantity"
    symbol = r"F^{\mathrm{exp,yr}}"
    unit_category = {"energy_quantity": 1}
    indices = (SetCarriers, SetNodes, SetYears)
    formulation = (
        r"\sum_{\idx{set_representative_hours} \in \set{set_representative_hours}}"
        r" \sym{weight_representative_hours} \, \sym{flow_export}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        return (m.var(FlowExport) * m.param(WeightRepresentativeHours)).sum(
            "set_representative_hours"
        )
