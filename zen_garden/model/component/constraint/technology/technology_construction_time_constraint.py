"""Capacity commissioning constraint."""

from zen_garden.model.component.algebra import align_to, combine
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.technology.capacity_additions_from_new_investments import (  # noqa: E501
    CapacityAdditionsFromNewInvestments,
)
from zen_garden.model.component.expression.technology.capacity_additions_from_pre_horizon_investments import (  # noqa: E501
    CapacityAdditionsFromPreHorizonInvestments,
)
from zen_garden.model.component.mask.technology import CapacityAdditionEligibleMask
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.variable.technology.capacity_addition import (
    CapacityAddition,
)
from zen_garden.model.model_view import ModelViewProtocol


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
    def define(m: ModelViewProtocol):
        lhs = combine(
            m.var(CapacityAddition), -m.expr(CapacityAdditionsFromNewInvestments)
        )
        rhs = align_to(m.expr(CapacityAdditionsFromPreHorizonInvestments), lhs)
        return lhs == rhs
