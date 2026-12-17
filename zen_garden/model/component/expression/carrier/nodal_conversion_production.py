"""Nodal carrier production by conversion technologies."""

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.set.energy_system import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.variable.conversion_technology.flow_conversion_output import (  # noqa: E501
    FlowConversionOutput,
)
from zen_garden.model.model_view import ModelViewProtocol


class NodalConversionProduction(GenericExpression):
    """Aggregate conversion output flow by carrier and node."""

    name = "nodal_conversion_production"
    symbol = r"F^{\mathrm{conv,out}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    formulation = (
        r"\sum_{\idx{set_conversion_technologies} \in"
        r" \set{set_conversion_technologies}:\, \idx{set_carriers} \in"
        r" \mathcal{C}^{\mathrm{out}}_{\idx{set_conversion_technologies}}}"
        r" \sym{flow_conversion_output}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        # The flow exists only for the output carriers of each technology (index
        # relation of the variable); all other entries are masked.
        return m.var(FlowConversionOutput).sum("set_conversion_technologies")
