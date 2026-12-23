from zen_garden.model.component.parameter.parameter import DerivedParameter
from zen_garden.model.component.parameter.storage_technology.capacity_existing_energy import (  # noqa: E501
    CapacityExistingEnergy,
)
from zen_garden.model.component.parameter.technology._existing_quantity import (
    compute_existing_quantity,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.model_view import ModelViewProtocol


class ExistingCapacitiesEnergy(DerivedParameter):
    """Existing storage energy capacity available in each modeled year."""

    name = "existing_capacities_energy"
    symbol = r"e^{\mathrm{existing}}"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    doc = "Existing storage energy capacity remaining in each modeled year."
    unit_category = {"energy_quantity": 1}

    @staticmethod
    def compute(m: ModelViewProtocol):
        """Aggregate active existing storage-energy vintages."""
        return compute_existing_quantity(m, CapacityExistingEnergy, storage_energy=True)
