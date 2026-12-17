"""Storage-level change after standing losses."""

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.helper.storage_technology.storage_time import (
    get_previous_storage_time_step_arrays,
)
from zen_garden.model.component.parameter.energy_system.duration_representative_hours_storage import (  # noqa: E501
    DurationRepresentativeHoursStorage,
)
from zen_garden.model.component.parameter.storage_technology.self_discharge import (
    SelfDischarge,
)
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHoursStorage,
    SetYears,
)
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.storage_level import (
    StorageLevel,
)
from zen_garden.model.model_view import ModelViewProtocol


class StorageLevelChangeAfterSelfDischarge(GenericExpression):
    """Change of the storage level against the self-discharged predecessor level."""

    name = "storage_level_change_after_self_discharge"
    symbol = r"\Delta S^{\mathrm{level,self}}"
    unit_category = {"energy_quantity": 1}
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHoursStorage,
    )
    formulation = (
        r"\sym{storage_level} - (1 - \sym{self_discharge})"
        r"^{\sym{duration_representative_hours_storage}} \, "
        r"\sym[h,n,y',\tilde{r}']{storage_level} \quad \text{if } "
        r"(y, \tilde{r}) \text{ is coupled to its predecessor } (y', \tilde{r}'), "
        r"\text{ else } 0"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        previous_year, previous_hour, coupling_mask = (
            get_previous_storage_time_step_arrays(m)
        )
        self_discharge = m.param(SelfDischarge)
        duration = m.param(DurationRepresentativeHoursStorage)
        storage_level = m.var(StorageLevel)
        previous_level = storage_level.sel(
            set_years=previous_year,
            set_representative_hours_storage=previous_hour,
        )
        change = storage_level - (1 - self_discharge) ** duration * previous_level
        return change.where(coupling_mask, 0.0)
