from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetCarriers, SetNodes, SetYears


class AvailabilityExportYearly(InputParameter):
    """Parameter which specifies the yearly availability of carrier export."""

    name = "availability_export_yearly"
    symbol = r"a^{\mathrm{exp,yr}}"
    indices = (SetCarriers, SetNodes, SetYears)
    doc = (
        "Parameter which specifies the maximum energy that can be exported to "
        "outside the system boundaries for the entire year."
    )
    unit_category = {"energy_quantity": 1}
