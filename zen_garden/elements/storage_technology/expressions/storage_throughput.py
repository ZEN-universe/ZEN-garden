"""Combined charging and discharging activity of storage technologies."""

from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.storage_technology.variables.flow_storage_charge import (
    FlowStorageCharge,
)
from zen_garden.elements.storage_technology.variables.flow_storage_discharge import (
    FlowStorageDischarge,
)
from zen_garden.elements.technology.sets.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.component_types.expression import GenericExpression


class StorageThroughput(GenericExpression):
    """Charging plus discharging flow of storage on generic technology indices."""

    name = "storage_throughput"
    symbol = r"F^{\mathrm{ch,dis}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHours,
    )
    formulation = (
        r"\sym[h,p,y,r]{flow_storage_charge} + \sym[h,p,y,r]{flow_storage_discharge} "
        r"\quad \text{if } h \in \set{set_storage_technologies},\ "
        r"p \in \set{set_nodes}"
    )

    @classmethod
    def should_construct(cls, model_constructor):
        return bool(model_constructor.optimization_model.sets[SetStorageTechnologies])

    @staticmethod
    def define(m):
        return (m.var(FlowStorageCharge) + m.var(FlowStorageDischarge)).rename(
            {
                "set_storage_technologies": "set_technologies",
                "set_nodes": "set_location",
            }
        )
