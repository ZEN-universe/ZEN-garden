import numpy as np

from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.mask.technology import CapacityAdditionEligibleMask
from zen_garden.model.component.parameter.technology.capacity_addition_max import (
    CapacityAdditionMax,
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


class TechnologyMaxCapacityAdditionConstraint(GenericConstraint):
    """Limit capacity additions to the maximum addition of an installation."""

    name = "constraint_technology_max_capacity_addition"
    indices = (SetTechnologies, SetLocation, SetYears)
    masks = (CapacityAdditionEligibleMask,)
    formulation = (
        r"\sym{capacity_addition} \le \sym{capacity_addition_max} \, "
        r"\sym{technology_installation} \quad \text{if } 0 < "
        r"\sym{capacity_addition_max} < \infty"
    )

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        maximum = m.param(CapacityAdditionMax)
        mask = (maximum != np.inf) & (maximum != 0) & maximum.notnull()
        return bool(mask.any().item())

    @staticmethod
    def define(m: ModelViewProtocol):
        maximum = m.param(CapacityAdditionMax)
        # Rows with a zero, missing or infinite maximum are multiplied by zero.
        selected = (maximum != np.inf) & (maximum != 0) & maximum.notnull()
        lhs = selected * (
            maximum * m.var(TechnologyInstallation) - m.var(CapacityAddition)
        )
        return lhs >= 0
