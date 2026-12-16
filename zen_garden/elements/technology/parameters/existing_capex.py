from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.parameters._existing_quantity import (
    compute_existing_quantity,
)
from zen_garden.elements.technology.parameters.capex_capacity_existing import (
    CapexCapacityExisting,
)
from zen_garden.elements.technology.parameters.lifetime import Lifetime
from zen_garden.elements.technology.parameters.lifetime_existing import LifetimeExisting
from zen_garden.model.component_types.parameter import DerivedParameter


class ExistingCapex(DerivedParameter):
    """Outstanding capex of existing capacity still available at each year.

    Derived at construction time by aggregating :data:`capex_capacity_existing`
    over the vintages whose remaining lifetime still covers the investment year.
    It is not loaded from input data and is rebuilt every rolling-horizon step
    because the underlying existing capacities change between steps.
    """

    name = "existing_capex"
    symbol = r"k^{\mathrm{existing,capex}}"
    indices = (SetTechnologies, SetLocation, SetYears)
    doc = "Overnight capital cost associated with existing capacity."
    unit_category = {"money": 1}
    dependencies = (CapexCapacityExisting, LifetimeExisting, Lifetime)

    @staticmethod
    def compute(m):
        """Return outstanding CAPEX available in each modeled year."""
        return compute_existing_quantity(m, CapexCapacityExisting)
