from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies


class CapexSpecificStorageEnergy(InputParameter):
    """CAPEX per unit of added storage energy capacity."""

    name = "capex_specific_storage_energy"
    symbol = r"\kappa^{\mathrm{cap,E}}"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    doc = "Specific CAPEX of storage energy capacity."
    unit_category = {"money": 1, "energy_quantity": -1}
