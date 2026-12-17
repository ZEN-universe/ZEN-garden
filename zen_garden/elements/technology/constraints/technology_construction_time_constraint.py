"""Capacity commissioning constraint."""

from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.expressions.capacity_additions_from_new_investments import (  # noqa: E501
    CapacityAdditionsFromNewInvestments,
)
from zen_garden.elements.technology.expressions.capacity_additions_from_pre_horizon_investments import (  # noqa: E501
    CapacityAdditionsFromPreHorizonInvestments,
)
from zen_garden.elements.technology.masks import CapacityAdditionEligibleMask
from zen_garden.elements.technology.variables.capacity_addition import CapacityAddition
from zen_garden.model.algebra import align_to, combine
from zen_garden.model.component.constraint.constraint import GenericConstraint


class TechnologyConstructionTimeConstraint(GenericConstraint):
    """Link capacity additions to investments using construction lead time."""

    name = "constraint_technology_construction_time"
    indices = (SetTechnologies, SetLocation, SetYears)
    masks = (CapacityAdditionEligibleMask,)
    formulation = (
        r"\sym{capacity_addition} = \sym{capacity_additions_from_new_investments}"
        r" + \sym{capacity_additions_from_pre_horizon_investments}"
    )

    @staticmethod
    def define(m):
        lhs = combine(
            m.var(CapacityAddition), -m.expr(CapacityAdditionsFromNewInvestments)
        )
        rhs = align_to(m.expr(CapacityAdditionsFromPreHorizonInvestments), lhs)
        return lhs == rhs
