"""Reference-carrier flow of conversion technologies."""

from zen_garden.model.component.algebra import align_to
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetConversionTechnologies
from zen_garden.model.component.set.technology.relation_technology_reference_carrier import (  # noqa: E501
    RelationTechnologyReferenceCarrier,
)
from zen_garden.model.component.variable.conversion_technology.flow_conversion_input import (  # noqa: E501
    FlowConversionInput,
)
from zen_garden.model.component.variable.conversion_technology.flow_conversion_output import (  # noqa: E501
    FlowConversionOutput,
)
from zen_garden.model.model_view import ModelViewProtocol


class ConversionReferenceFlow(GenericExpression):
    """Select each conversion technology's configured reference-carrier flow."""

    name = "conversion_reference_flow"
    symbol = r"F^{\mathrm{ref}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (
        SetConversionTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    formulation = (
        r"\sym[h,c^{\mathrm{ref}}_{h},n,y,r]{flow_conversion_input}"
        r" + \sym[h,c^{\mathrm{ref}}_{h},n,y,r]{flow_conversion_output}"
        r" \quad \text{with } c^{\mathrm{ref}}_{h} \text{ the reference carrier of } h"
        r" \text{ (a missing flow counts as zero)}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        input_flow = m.var(FlowConversionInput)
        output_flow = m.var(FlowConversionOutput)
        reference_mask = m.relation(
            RelationTechnologyReferenceCarrier,
            dimensions=("set_conversion_technologies", "set_carriers"),
        )
        input_mask = align_to(reference_mask, input_flow, fill=False)
        output_mask = align_to(reference_mask, output_flow, fill=False)
        return input_flow.where(input_mask).sum("set_carriers") + output_flow.where(
            output_mask
        ).sum("set_carriers")
