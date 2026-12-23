from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.mask.technology import CapacityAdditionEligibleMask
from zen_garden.model.component.parameter.technology.capacity_addition_min import (
    CapacityAdditionMin,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.variable.technology.capacity_addition import (
    CapacityAddition,
)
from zen_garden.model.component.variable.technology.technology_installation import (
    TechnologyInstallation,
)
from zen_garden.model.model_view import ModelViewProtocol


class TechnologyMinCapacityAdditionConstraint(GenericConstraint):
    """Require at least the minimum capacity addition of an installation."""

    name = "constraint_technology_min_capacity_addition"
    indices = (SetTechnologies, SetLocation, SetYears)
    masks = (CapacityAdditionEligibleMask,)
    formulation = (
        r"\sym{capacity_addition} \ge \sym{capacity_addition_min} \, "
        r"\sym{technology_installation} \quad \text{if } "
        r"\sym{capacity_addition_min} \ne 0"
    )

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        minimum = m.param(CapacityAdditionMin)
        return bool(((minimum != 0) & minimum.notnull()).any().item())

    @staticmethod
    def define(m: ModelViewProtocol):
        minimum = m.param(CapacityAdditionMin)
        # Rows with a zero or missing minimum are multiplied by zero.
        selected = (minimum != 0) & minimum.notnull()
        lhs = selected * (
            minimum * m.var(TechnologyInstallation) - m.var(CapacityAddition)
        )
        return lhs <= 0
