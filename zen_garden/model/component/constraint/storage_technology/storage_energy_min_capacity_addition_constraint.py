from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.mask.storage_technology import (
    EnergyCapacityAdditionEligibleMask,
)
from zen_garden.model.component.parameter.storage_technology.capacity_addition_min_energy import (  # noqa: E501
    CapacityAdditionMinEnergy,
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


class StorageEnergyMinCapacityAdditionConstraint(GenericConstraint):
    """Enforce the minimum storage energy-capacity addition."""

    name = "constraint_storage_energy_min_capacity_addition"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    masks = (EnergyCapacityAdditionEligibleMask,)
    formulation = (
        r"\sym{capacity_addition_min_energy} \, \sym{technology_installation_energy}"
        r" \le \sym{capacity_addition_energy} \quad "
        r"\text{if } \sym{capacity_addition_min_energy} \ne 0"
    )

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        minimum = m.param(CapacityAdditionMinEnergy)
        return bool(((minimum != 0) & minimum.notnull()).any().item())

    @staticmethod
    def define(m: ModelViewProtocol):
        minimum = m.param(CapacityAdditionMinEnergy)
        mask = (minimum != 0) & minimum.notnull()
        lhs = mask * (
            minimum * m.var(TechnologyInstallationEnergy)
            - m.var(CapacityAdditionEnergy)
        )
        return lhs <= 0
