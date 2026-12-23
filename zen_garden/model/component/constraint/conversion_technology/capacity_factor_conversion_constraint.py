from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.conversion_technology.conversion_reference_flow import (  # noqa: E501
    ConversionReferenceFlow,
)
from zen_garden.model.component.mask.technology import PowerOperationMask
from zen_garden.model.component.parameter.technology.max_load import MaxLoad
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetConversionTechnologies
from zen_garden.model.component.variable.technology.capacity import Capacity
from zen_garden.model.model_view import ModelViewProtocol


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
    def define(m: ModelViewProtocol):
        available = m.param(MaxLoad, restrict=True) * m.var(Capacity, restrict=True)
        return available - m.expr(ConversionReferenceFlow) >= 0
