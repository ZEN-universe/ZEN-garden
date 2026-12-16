from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.storage_technology.parameters.capacity_existing_energy import (
    CapacityExistingEnergy,
)
from zen_garden.elements.technology.parameters._existing_quantity import (
    compute_existing_quantity,
)
from zen_garden.elements.technology.parameters.lifetime import Lifetime
from zen_garden.elements.technology.parameters.lifetime_existing import LifetimeExisting
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component_types.parameter import DerivedParameter


class ExistingCapacitiesEnergy(DerivedParameter):
    """Existing storage energy capacity available in each modeled year."""

    name = "existing_capacities_energy"
    symbol = r"e^{\mathrm{existing}}"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    doc = "Existing storage energy capacity remaining in each modeled year."
    unit_category = {"energy_quantity": 1}
    dependencies = (CapacityExistingEnergy, LifetimeExisting, Lifetime)

    @staticmethod
    def compute(m):
        """Aggregate active existing storage-energy vintages."""
        return compute_existing_quantity(m, CapacityExistingEnergy, storage_energy=True)
