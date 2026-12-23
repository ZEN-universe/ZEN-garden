from zen_garden.model.component.algebra import align_to, combine, normalize_constant
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.conversion_technology.conversion_dependent_flow import (  # noqa: E501
    ConversionDependentFlow,
)
from zen_garden.model.component.expression.conversion_technology.conversion_reference_flow import (  # noqa: E501
    ConversionReferenceFlow,
)
from zen_garden.model.component.parameter.conversion_technology.conversion_factor import (  # noqa: E501
    ConversionFactor,
)
from zen_garden.model.component.set.energy_system import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetConversionTechnologies
from zen_garden.model.model_view import ModelViewProtocol


class CarrierConversionConstraint(GenericConstraint):
    """Couple dependent-carrier flows to conversion reference flow."""

    name = "constraint_carrier_conversion"
    indices = (
        SetConversionTechnologies,
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    formulation = (
        r"\sym{conversion_dependent_flow} ="
        r" \sym{conversion_factor} \, \sym{conversion_reference_flow}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        dependent_flow = m.expr(ConversionDependentFlow)
        conversion_factor = align_to(m.param(ConversionFactor), dependent_flow)
        reference_flow = m.expr(ConversionReferenceFlow).broadcast_like(
            conversion_factor
        )
        converted_reference_flow = normalize_constant(
            -conversion_factor * reference_flow
        )
        return combine(dependent_flow, converted_reference_flow) == 0
