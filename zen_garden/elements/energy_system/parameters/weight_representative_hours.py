from zen_garden.elements.energy_system.sets import SetRepresentativeHours, SetYears
from zen_garden.model.component.parameter.parameter import InputParameter


class WeightRepresentativeHours(InputParameter):
    """Amount of original time represented by each operational hour."""

    name = "weight_representative_hours"
    symbol = r"w"
    indices = (SetYears, SetRepresentativeHours)
    doc = "Number of original hours represented by a representative hour."
    unit_category = {"time": 1}
    squeeze_singleton = False

    @classmethod
    def get_input_data(cls, element):
        """Retain weights populated by time-series aggregation."""
        return None
