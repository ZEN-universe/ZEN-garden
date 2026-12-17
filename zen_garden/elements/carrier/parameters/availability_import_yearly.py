from zen_garden.elements.energy_system.sets import SetCarriers, SetNodes, SetYears
from zen_garden.model.component.parameter.parameter import InputParameter


class AvailabilityImportYearly(InputParameter):
    """Parameter which specifies the yearly availability of carrier import."""

    name = "availability_import_yearly"
    symbol = r"a^{\mathrm{imp,yr}}"
    indices = (SetCarriers, SetNodes, SetYears)
    doc = (
        "Parameter which specifies the maximum energy that can be imported "
        "from outside the system boundaries for the entire year."
    )
    unit_category = {"energy_quantity": 1}
