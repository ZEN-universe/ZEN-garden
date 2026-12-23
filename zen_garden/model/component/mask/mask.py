"""Reusable structural masks for optimization-model components."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, final

import xarray as xr

from zen_garden.model.component.algebra import validate_component_indices
from zen_garden.model.component.building_blocks import (
    HasIndices,
)
from zen_garden.model.component.component import GenericComponent

if TYPE_CHECKING:
    from zen_garden.model.builder import ModelBuilder
    from zen_garden.model.model_view import ModelViewProtocol


class GenericMask(HasIndices, GenericComponent):
    """Base class for reusable variable and constraint construction masks.

    Masks are built after all parameters and before any variables. They may
    therefore depend on sets, parameters, configuration, time mappings, and
    other masks, but never on variables or constraints. ``get_mask(m)``
    reads them through the model view: ``m.mask(X)`` returns mask ``X``,
    building it first if needed, and ``m.param(X)`` and ``m.sets`` the data.
    """

    _abstract_component = True

    @classmethod
    @final
    def build(cls, builder: "ModelBuilder") -> None:
        """Construct, validate and register this structural mask."""
        from zen_garden.model.model_view import ModelView

        mask = cls.get_mask(ModelView(builder, cls))
        if not isinstance(mask, xr.DataArray) or mask.dtype != bool:
            raise TypeError(f"Mask {cls.name!r} must build a boolean DataArray")
        mask = mask.fillna(False)
        validate_component_indices(cls.name, cls.indices, mask)
        builder.optimization_model.masks.add(cls, mask)

    @classmethod
    @abstractmethod
    def get_mask(cls, m: "ModelViewProtocol") -> xr.DataArray:
        """Return the structural mask using canonical model dimensions."""
