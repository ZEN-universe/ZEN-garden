"""Overnight CAPEX of storage-capacity additions."""

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.storage_technology.capex_specific_storage import (  # noqa: E501
    CapexSpecificStorage,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.set.energy_system.set_nodes import SetNodes
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.component.variable.technology.capacity_addition import (
    CapacityAddition,
)
from zen_garden.model.model_view import ModelViewProtocol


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
    def should_construct(cls, m: ModelViewProtocol):
        return bool(m.sets[SetStorageTechnologies])

    @staticmethod
    def define(m: ModelViewProtocol):
        addition = m.var(CapacityAddition).sel(
            set_technologies=m.sets[SetStorageTechnologies],
            set_location=m.sets[SetNodes],
        )
        specific = m.param(CapexSpecificStorage).rename(
            set_storage_technologies="set_technologies", set_nodes="set_location"
        )
        return specific * addition
