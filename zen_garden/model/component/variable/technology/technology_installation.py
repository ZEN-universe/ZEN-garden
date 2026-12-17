from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.masks import (
    CapacityAdditionEligibleMask,
    InstallationRelevantMask,
)
from zen_garden.model.component.variable.variable import GenericVariable


class TechnologyInstallation(GenericVariable):
    """Variable for technology installation."""

    name = "technology_installation"
    symbol = r"z^{\mathrm{install}}"
    indices = (SetTechnologies, SetLocation, SetYears)
    doc = (
        "Binary variable which equals 1 if technology h is installed at "
        "location p and period y, else 0."
    )
    unit_category = {}
    variable_type = "binary"
    masks = (CapacityAdditionEligibleMask, InstallationRelevantMask)
    mask_default_value = 0.0
