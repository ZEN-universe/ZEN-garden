"""Dependent-carrier flow of conversion technologies."""

from zen_garden.model.component.algebra import align_to, combine
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.set.conversion_technology.relation_conversion_technology_dependent_carrier import (  # noqa: E501
    RelationConversionTechnologyDependentCarrier,
)
from zen_garden.model.component.set.energy_system import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetConversionTechnologies
from zen_garden.model.component.variable.conversion_technology.flow_conversion_input import (  # noqa: E501
    FlowConversionInput,
)
from zen_garden.model.component.variable.conversion_technology.flow_conversion_output import (  # noqa: E501
    FlowConversionOutput,
)
from zen_garden.model.model_view import ModelViewProtocol


class ConversionDependentFlow(GenericExpression):
    """Input or output flow of each dependent (non-reference) conversion carrier."""

    name = "conversion_dependent_flow"
    symbol = r"F^{\mathrm{conv}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (
        SetConversionTechnologies,
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    formulation = (
        r"\sym{flow_conversion_input} + \sym{flow_conversion_output}"
        r" \quad \text{for } \idx{set_carriers} \neq c^{\mathrm{ref}}_{h}"
        r" \text{ an input or output carrier of } \idx{set_conversion_technologies}"
        r" \text{ (a missing flow counts as zero)}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        input_flow = m.var(FlowConversionInput)
        output_flow = m.var(FlowConversionOutput)
        dependent_mask = m.relation(RelationConversionTechnologyDependentCarrier)
        input_mask = align_to(dependent_mask, input_flow, fill=False)
        output_mask = align_to(dependent_mask, output_flow, fill=False)
        return combine(input_flow.where(input_mask), 1 * output_flow.where(output_mask))
