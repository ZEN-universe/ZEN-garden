import numpy as np

from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.storage_technology.masks import (
    EnergyCapacityAdditionEligibleMask,
)
from zen_garden.elements.storage_technology.parameters.capacity_addition_max_energy import (  # noqa: E501
    CapacityAdditionMaxEnergy,
)
from zen_garden.elements.storage_technology.variables.capacity_addition_energy import (
    CapacityAdditionEnergy,
)
from zen_garden.elements.storage_technology.variables.technology_installation_energy import (  # noqa: E501
    TechnologyInstallationEnergy,
)
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component_types.constraint import GenericConstraint


class StorageEnergyMaxCapacityAdditionConstraint(GenericConstraint):
    """Enforce the maximum storage energy-capacity addition."""

    name = "constraint_storage_energy_max_capacity_addition"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    masks = (EnergyCapacityAdditionEligibleMask,)
    formulation = (
        r"\sym{capacity_addition_energy} \le \sym{capacity_addition_max_energy} \, "
        r"\sym{technology_installation_energy} \quad "
        r"\text{if } 0 \ne \sym{capacity_addition_max_energy} < \infty"
    )

    @classmethod
    def should_construct(cls, model_constructor):
        maximum = model_constructor.optimization_model.parameters[
            CapacityAdditionMaxEnergy
        ]
        mask = (maximum != np.inf) & (maximum != 0) & maximum.notnull()
        return bool(mask.any().item())

    @staticmethod
    def define(m):
        maximum = m.param(CapacityAdditionMaxEnergy)
        mask = (maximum != np.inf) & (maximum != 0) & maximum.notnull()
        lhs = mask * (
            maximum * m.var(TechnologyInstallationEnergy)
            - m.var(CapacityAdditionEnergy)
        )
        return lhs >= 0
