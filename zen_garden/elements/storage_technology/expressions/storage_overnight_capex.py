"""Overnight CAPEX of storage-capacity additions."""

from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.energy_system.sets.set_nodes import SetNodes
from zen_garden.elements.storage_technology.parameters.capex_specific_storage import (
    CapexSpecificStorage,
)
from zen_garden.elements.technology.sets.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.elements.technology.variables.capacity_addition import CapacityAddition
from zen_garden.model.component_types.expression import GenericExpression


class StorageOvernightCapex(GenericExpression):
    """Investment cost of storage power-capacity additions."""

    name = "storage_overnight_capex"
    symbol = r"I^{\mathrm{stor}}"
    unit_category = {"money": 1}
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\sym[h,p,y]{capex_specific_storage} \, \sym{capacity_addition} "
        r"\quad \text{if } h \in \set{set_storage_technologies},\ "
        r"p \in \set{set_nodes}"
    )

    @classmethod
    def should_construct(cls, model_constructor):
        return bool(model_constructor.optimization_model.sets[SetStorageTechnologies])

    @staticmethod
    def define(m):
        addition = m.var(CapacityAddition).sel(
            set_technologies=m.sets[SetStorageTechnologies],
            set_location=m.sets[SetNodes],
        )
        specific = m.param(CapexSpecificStorage).rename(
            set_storage_technologies="set_technologies", set_nodes="set_location"
        )
        return specific * addition
