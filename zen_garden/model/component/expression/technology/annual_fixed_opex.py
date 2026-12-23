"""Annual fixed operating expenditure."""

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.storage_technology.opex_specific_fixed_energy import (  # noqa: E501
    OpexSpecificFixedEnergy,
)
from zen_garden.model.component.parameter.technology.opex_specific_fixed import (
    OpexSpecificFixed,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.component.variable.storage_technology.capacity_energy import (
    CapacityEnergy,
)
from zen_garden.model.component.variable.technology.capacity import Capacity
from zen_garden.model.model_view import ModelViewProtocol


class AnnualFixedOpex(GenericExpression):
    """Fixed OPEX of installed power capacity and storage energy capacity."""

    name = "annual_fixed_opex"
    symbol = r"C^{\mathrm{op,fix}}"
    unit_category = {"money": 1}
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\sym{opex_specific_fixed} \, \sym{capacity}"
        r" + \sym[h,p,y]{opex_specific_fixed_energy} \, \sym[h,p,y]{capacity_energy}"
        r" \quad \text{with the second term only for } "
        r"h \in \set{set_storage_technologies}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        power_cost = m.param(OpexSpecificFixed) * m.var(Capacity)
        # Read in every case, so that the reads do not depend on the sets; the
        # storage variable and parameter exist (empty) without storage.
        storage_energy_cost = m.param(OpexSpecificFixedEnergy) * m.var(CapacityEnergy)
        if not m.sets[SetStorageTechnologies]:
            return power_cost
        storage_energy_cost = storage_energy_cost.rename(
            {
                "set_storage_technologies": "set_technologies",
                "set_nodes": "set_location",
            }
        )
        return power_cost + storage_energy_cost
