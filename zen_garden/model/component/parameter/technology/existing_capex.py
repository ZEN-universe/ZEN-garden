from zen_garden.model.component.parameter.parameter import DerivedParameter
from zen_garden.model.component.parameter.technology._existing_quantity import (
    compute_existing_quantity,
)
from zen_garden.model.component.parameter.technology.capex_capacity_existing import (
    CapexCapacityExisting,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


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

    @staticmethod
    def compute(m: ModelViewProtocol):
        """Return outstanding CAPEX available in each modeled year."""
        return compute_existing_quantity(m, CapexCapacityExisting)
