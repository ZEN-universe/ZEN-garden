from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.storage_technology.parameters.capex_capacity_existing_energy import (  # noqa: E501
    CapexCapacityExistingEnergy,
)
from zen_garden.elements.technology.parameters._existing_quantity import (
    compute_existing_quantity,
)
from zen_garden.elements.technology.parameters.lifetime import Lifetime
from zen_garden.elements.technology.parameters.lifetime_existing import LifetimeExisting
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component_types.parameter import DerivedParameter


class ExistingCapexEnergy(DerivedParameter):
    """Outstanding existing storage-energy CAPEX in each modeled year."""

    name = "existing_capex_energy"
    symbol = r"c^{\mathrm{existing,E}}"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    doc = "Outstanding CAPEX of existing storage energy capacity by year."
    unit_category = {"money": 1}
    dependencies = (CapexCapacityExistingEnergy, LifetimeExisting, Lifetime)

    @staticmethod
    def compute(m):
        """Aggregate active existing storage-energy CAPEX vintages."""
        return compute_existing_quantity(
            m, CapexCapacityExistingEnergy, storage_energy=True
        )
