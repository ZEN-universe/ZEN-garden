from zen_garden.elements.energy_system.sets import SetTechnologies
from zen_garden.model.component.parameter.parameter import InputParameter


class CapacityAdditionUnbounded(InputParameter):
    """Unbounded capacity addition that can be added each year."""

    name = "capacity_addition_unbounded"
    symbol = r"k^{\mathrm{add,free}}"
    indices = (SetTechnologies,)
    doc = (
        "Parameter which specifies the unbounded capacity addition that can "
        "be added each year (only for delayed technology deployment)."
    )
    unit_category = {"energy_quantity": 1, "time": -1}
