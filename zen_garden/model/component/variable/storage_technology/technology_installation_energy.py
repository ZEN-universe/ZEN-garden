from zen_garden.model.component.mask.storage_technology.energy_capacity_addition_eligible_mask import (  # noqa: E501
    EnergyCapacityAdditionEligibleMask,
)
from zen_garden.model.component.mask.storage_technology.energy_installation_relevant_mask import (  # noqa: E501
    EnergyInstallationRelevantMask,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.variable import GenericVariable


class TechnologyInstallationEnergy(GenericVariable):
    """Whether storage energy capacity is installed in a year."""

    name = "technology_installation_energy"
    symbol = r"z^{\mathrm{install,E}}"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    doc = "One when storage energy capacity is installed at node n in year y."
    unit_category = {}
    variable_type = "binary"
    masks = (
        EnergyCapacityAdditionEligibleMask,
        EnergyInstallationRelevantMask,
    )
    mask_default_value = 0.0
