"""Annual imported carrier quantity."""

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.energy_system.weight_representative_hours import (  # noqa: E501
    WeightRepresentativeHours,
)
from zen_garden.model.component.set.energy_system import SetCarriers, SetNodes, SetYears
from zen_garden.model.component.variable.carrier.flow_import import FlowImport
from zen_garden.model.model_view import ModelViewProtocol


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
    def define(m: ModelViewProtocol):
        return (m.var(FlowImport) * m.param(WeightRepresentativeHours)).sum(
            "set_representative_hours"
        )
