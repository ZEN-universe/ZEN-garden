import numpy as np

from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.mask.storage_technology import (
    EnergyCapacityAdditionEligibleMask,
)
from zen_garden.model.component.parameter.storage_technology.capacity_addition_max_energy import (  # noqa: E501
    CapacityAdditionMaxEnergy,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.capacity_addition_energy import (  # noqa: E501
    CapacityAdditionEnergy,
)
from zen_garden.model.component.variable.storage_technology.technology_installation_energy import (  # noqa: E501
    TechnologyInstallationEnergy,
)
from zen_garden.model.model_view import ModelViewProtocol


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
    def should_construct(cls, m: ModelViewProtocol):
        maximum = m.param(CapacityAdditionMaxEnergy)
        mask = (maximum != np.inf) & (maximum != 0) & maximum.notnull()
        return bool(mask.any().item())

    @staticmethod
    def define(m: ModelViewProtocol):
        maximum = m.param(CapacityAdditionMaxEnergy)
        mask = (maximum != np.inf) & (maximum != 0) & maximum.notnull()
        lhs = mask * (
            maximum * m.var(TechnologyInstallationEnergy)
            - m.var(CapacityAdditionEnergy)
        )
        return lhs >= 0
