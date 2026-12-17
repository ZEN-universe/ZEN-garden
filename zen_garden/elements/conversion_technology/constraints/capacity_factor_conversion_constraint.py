from zen_garden.elements.conversion_technology.expressions.conversion_reference_flow import (  # noqa: E501
    ConversionReferenceFlow,
)
from zen_garden.elements.energy_system.sets import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.elements.technology.masks import PowerOperationMask
from zen_garden.elements.technology.parameters.max_load import MaxLoad
from zen_garden.elements.technology.sets import SetConversionTechnologies
from zen_garden.elements.technology.variables.capacity import Capacity
from zen_garden.model.component.constraint.constraint import GenericConstraint


class CapacityFactorConversionConstraint(GenericConstraint):
    """Limit the reference flow to the installed capacity times the maximum load."""

    name = "constraint_capacity_factor_conversion"
    indices = (
        SetConversionTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    masks = (PowerOperationMask,)
    formulation = (
        r"\sym{conversion_reference_flow} \le"
        r" \sym[h,n,y,r]{max_load} \, \sym[h,n,y]{capacity}"
    )

    @staticmethod
    def define(m):
        available = m.param(MaxLoad, restrict=True) * m.var(Capacity, restrict=True)
        return available - m.expr(ConversionReferenceFlow) >= 0
