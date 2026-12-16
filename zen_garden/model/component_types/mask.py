"""Reusable structural masks for optimization-model components."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, ClassVar, final

import xarray as xr

from zen_garden.model.component_types.building_blocks import (
    HasIndices,
    is_abstract_component,
)
from zen_garden.model.component_types.component import GenericComponent
from zen_garden.model.linear_expression import validate_component_indices

if TYPE_CHECKING:
    from zen_garden.model.constructor import ModelConstructor
    from zen_garden.model.model_view import ModelView


class GenericMask(HasIndices, GenericComponent):
    """Base class for reusable variable and constraint construction masks.

    Masks are built after all parameters and before any variables. They may
    therefore depend on sets, parameters, configuration, time mappings, and
    other masks, but never on variables or constraints. ``get_mask(m)``
    reads them through the model view: ``m.mask(X)`` returns an already built
    mask (list it in ``dependencies``), ``m.param(X)`` and ``m.sets`` the data.
    """

    dependencies: ClassVar[tuple[type["GenericMask"], ...]] = ()
    _abstract_component = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        if not all(
            isinstance(dependency, type) and issubclass(dependency, GenericMask)
            for dependency in cls.dependencies
        ):
            raise TypeError(
                f"{cls.__name__}.dependencies must contain GenericMask classes"
            )

    @classmethod
    @final
    def build(cls, model_constructor: "ModelConstructor") -> xr.DataArray:
        """Construct and validate this structural mask."""
        from zen_garden.model.model_view import ModelView

        mask = cls.get_mask(ModelView(model_constructor, cls))
        if not isinstance(mask, xr.DataArray) or mask.dtype != bool:
            raise TypeError(f"Mask {cls.name!r} must build a boolean DataArray")
        mask = mask.fillna(False)
        validate_component_indices(cls.name, cls.indices, mask)
        return mask

    @classmethod
    @abstractmethod
    def get_mask(cls, m: "ModelView") -> xr.DataArray:
        """Return the structural mask using canonical model dimensions."""
