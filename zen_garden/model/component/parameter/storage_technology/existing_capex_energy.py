from zen_garden.model.component.parameter.parameter import DerivedParameter
from zen_garden.model.component.parameter.storage_technology.capex_capacity_existing_energy import (  # noqa: E501
    CapexCapacityExistingEnergy,
)
from zen_garden.model.component.parameter.technology._existing_quantity import (
    compute_existing_quantity,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.model_view import ModelViewProtocol


class ExistingCapexEnergy(DerivedParameter):
    """Outstanding existing storage-energy CAPEX in each modeled year."""

    name = "existing_capex_energy"
    symbol = r"c^{\mathrm{existing,E}}"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    doc = "Outstanding CAPEX of existing storage energy capacity by year."
    unit_category = {"money": 1}

    @staticmethod
    def compute(m: ModelViewProtocol):
        """Aggregate active existing storage-energy CAPEX vintages."""
        return compute_existing_quantity(
            m, CapexCapacityExistingEnergy, storage_energy=True
        )
