from zen_garden.model.component.parameter.parameter import DerivedParameter
from zen_garden.model.model_view import ModelViewProtocol


class ModeledYearHours(DerivedParameter):
    """Number of operational hours represented by a modeled year."""

    name = "modeled_year_hours"
    symbol = r"T^{\mathrm{model}}"
    indices = ()
    doc = "Number of operational hours represented by a modeled year."
    unit_category = {"time": 1}

    @staticmethod
    def compute(m: ModelViewProtocol):
        """Return the configured number of hours of a modeled year."""
        return m.config.system.unaggregated_time_steps_per_year
