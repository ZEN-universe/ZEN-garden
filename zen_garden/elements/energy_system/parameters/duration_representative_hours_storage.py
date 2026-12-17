from zen_garden.elements.energy_system.sets import (
    SetRepresentativeHoursStorage,
    SetYears,
)
from zen_garden.model.component.parameter.parameter import InputParameter


class DurationRepresentativeHoursStorage(InputParameter):
    """Duration of each storage representative hour."""

    name = "duration_representative_hours_storage"
    symbol = r"\tau^{\mathrm{stor}}"
    indices = (SetYears, SetRepresentativeHoursStorage)
    doc = "Duration represented by a storage time step."
    unit_category = {"time": 1}
    squeeze_singleton = False

    @classmethod
    def get_input_data(cls, element):
        """Retain durations populated by time-series aggregation."""
        return None
