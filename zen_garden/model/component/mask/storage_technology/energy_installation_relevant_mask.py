import numpy as np
import xarray as xr

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.mask.storage_technology._utils import (
    canonical_storage_array,
)
from zen_garden.model.component.parameter.storage_technology.capacity_addition_max_energy import (  # noqa: E501
    CapacityAdditionMaxEnergy,
)
from zen_garden.model.component.parameter.storage_technology.capacity_addition_min_energy import (  # noqa: E501
    CapacityAdditionMinEnergy,
)
from zen_garden.model.component.parameter.storage_technology.capacity_limit_energy import (  # noqa: E501
    CapacityLimitEnergy,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


class EnergyInstallationRelevantMask(GenericMask):
    """Storage energy installation binaries with a nonzero model role."""

    name = "energy_installation_relevant"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        limit = canonical_storage_array(m.param(CapacityLimitEnergy))
        minimum = canonical_storage_array(m.param(CapacityAdditionMinEnergy))
        maximum = canonical_storage_array(m.param(CapacityAdditionMaxEnergy))
        mask = xr.zeros_like(limit, dtype=bool)
        mask |= minimum.notnull() & (minimum != 0)
        mask |= maximum.notnull() & np.isfinite(maximum) & (maximum != 0)
        return mask
