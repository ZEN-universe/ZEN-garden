from zen_garden.model.component.parameter.parameter import (
    InputParameter,
    ParameterInputData,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies


class CapexSpecificStorage(InputParameter):
    """Specific capex of storage technologies."""

    name = "capex_specific_storage"
    symbol = r"\kappa^{\mathrm{cap,stor}}"
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetYears,
    )
    doc = "Specific capex of power- and energy-rated storage capacity."
    unit_category = {"money": 1, "energy_quantity": -1, "time": 1}

    @classmethod
    def get_input_data(cls, element):
        """Load storage power-capacity CAPEX."""
        indices = ["set_nodes", "set_years"]
        value = element.element_data_loader.extract_input_data(
            cls.name,
            indices,
            {"money": 1, "energy_quantity": -1, "time": -1},
        )
        return ParameterInputData(value, element.units.get(cls.name))
