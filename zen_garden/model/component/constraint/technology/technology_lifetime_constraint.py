"""End-of-year available-capacity constraint."""

from zen_garden.model.component.algebra import align_to, combine
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.technology.surviving_capacity_additions import (  # noqa: E501
    SurvivingCapacityAdditions,
)
from zen_garden.model.component.mask.technology import CapacityAvailableMask
from zen_garden.model.component.parameter.technology.existing_capacities import (
    ExistingCapacities,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.variable.technology.capacity import Capacity
from zen_garden.model.model_view import ModelViewProtocol


class TechnologyLifetimeConstraint(GenericConstraint):
    """Define end-of-year capacity from existing and surviving vintages."""

    name = "constraint_technology_lifetime"
    indices = (SetTechnologies, SetLocation, SetYears)
    masks = (CapacityAvailableMask,)
    formulation = (
        r"\sym{capacity} = \sym{existing_capacities}"
        r" + \sym{surviving_capacity_additions}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        lhs = combine(m.var(Capacity), -m.expr(SurvivingCapacityAdditions))
        return lhs == align_to(m.param(ExistingCapacities), lhs, fill=None)
