from zen_garden.model.component.parameter.parameter import (
    InputParameter,
    ParameterInputData,
)
from zen_garden.model.component.parameter.technology.lifetime import Lifetime
from zen_garden.model.component.set.energy_system import SetLocation, SetTechnologies
from zen_garden.model.component.set.technology import SetExistingCapacityIds


class LifetimeExisting(InputParameter):
    """Parameter specifying the remaining lifetime of an existing technology."""

    name = "lifetime_existing"
    symbol = r"L^{\mathrm{ex}}"
    indices = (SetTechnologies, SetLocation, SetExistingCapacityIds)
    doc = "Parameter which specifies the remaining lifetime of an existing technology."
    unit_category = {}
    dependencies = (Lifetime,)

    @classmethod
    def get_input_data(cls, element):
        """Extract remaining lifetime for existing capacity vintages."""
        value = element.element_data_loader.extract_lifetime_existing(
            "capacity_existing", index_sets=cls._input_indices(element)
        )
        return ParameterInputData(value, element.units.get(cls.name))
