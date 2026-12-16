from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.storage_technology.masks import (
    EnergyCapacityAdditionEligibleMask,
)
from zen_garden.elements.storage_technology.parameters.capacity_addition_min_energy import (  # noqa: E501
    CapacityAdditionMinEnergy,
)
from zen_garden.elements.storage_technology.variables.capacity_addition_energy import (
    CapacityAdditionEnergy,
)
from zen_garden.elements.storage_technology.variables.technology_installation_energy import (  # noqa: E501
    TechnologyInstallationEnergy,
)
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component_types.constraint import GenericConstraint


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
    def should_construct(cls, model_constructor):
        minimum = model_constructor.optimization_model.parameters[
            CapacityAdditionMinEnergy
        ]
        return bool(((minimum != 0) & minimum.notnull()).any().item())

    @staticmethod
    def define(m):
        minimum = m.param(CapacityAdditionMinEnergy)
        mask = (minimum != 0) & minimum.notnull()
        lhs = mask * (
            minimum * m.var(TechnologyInstallationEnergy)
            - m.var(CapacityAdditionEnergy)
        )
        return lhs <= 0
