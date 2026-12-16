import numpy as np

from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.masks import CapacityAdditionEligibleMask
from zen_garden.elements.technology.parameters.capacity_addition_max import (
    CapacityAdditionMax,
)
from zen_garden.elements.technology.variables.capacity_addition import CapacityAddition
from zen_garden.elements.technology.variables.technology_installation import (
    TechnologyInstallation,
)
from zen_garden.model.component_types.constraint import GenericConstraint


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
    def should_construct(cls, model_constructor):
        maximum = model_constructor.optimization_model.parameters[CapacityAdditionMax]
        mask = (maximum != np.inf) & (maximum != 0) & maximum.notnull()
        return bool(mask.any().item())

    @staticmethod
    def define(m):
        maximum = m.param(CapacityAdditionMax)
        # Rows with a zero, missing or infinite maximum are multiplied by zero.
        selected = (maximum != np.inf) & (maximum != 0) & maximum.notnull()
        lhs = selected * (
            maximum * m.var(TechnologyInstallation) - m.var(CapacityAddition)
        )
        return lhs >= 0
