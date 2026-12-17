from zen_garden.model.component.parameter.parameter import (
    InputParameter,
    ParameterInputData,
)
from zen_garden.model.component.parameter.technology.lifetime import Lifetime
from zen_garden.model.component.set.energy_system import SetTechnologies


class DepreciationTime(InputParameter):
    """Depreciation time of a newly built technology."""

    name = "depreciation_time"
    symbol = r"L^{\mathrm{dep}}"
    indices = (SetTechnologies,)
    doc = (
        "Parameter which specifies the depreciation time of invested "
        "technologies (optional, default value is the lifetime)."
    )
    unit_category = {}
    dependencies = (Lifetime,)

    @classmethod
    def get_input_data(cls, element):
        """Load depreciation time or default it to technology lifetime."""
        if cls.name in element.element_data_loader.attribute_dict:
            value = element.element_data_loader.extract_input_data(
                cls.name, index_sets=[], unit_category={}
            )
            value[0] = max(element.config.system.interval_between_years, value[0])
        else:
            value = element.lifetime.copy()
        return ParameterInputData(value, element.units.get(cls.name))
