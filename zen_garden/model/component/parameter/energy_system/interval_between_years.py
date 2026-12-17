from zen_garden.model.component.parameter.parameter import DerivedParameter
from zen_garden.model.model_view import ModelViewProtocol


class IntervalBetweenYears(DerivedParameter):
    """Number of calendar years represented by one planning period."""

    name = "interval_between_years"
    symbol = r"\Delta y"
    indices = ()
    doc = "Number of calendar years represented by one planning period."
    unit_category = {"time": 1}

    @staticmethod
    def compute(m: ModelViewProtocol):
        """Return the configured interval between modeled years."""
        return m.config.system.interval_between_years
