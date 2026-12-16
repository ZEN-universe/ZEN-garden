"""Registry for structural model masks."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import xarray as xr

if TYPE_CHECKING:
    from zen_garden.model.component_types.mask import GenericMask
    from zen_garden.model.constructor import ModelConstructor

logger = logging.getLogger(__name__)


class MaskRegistry:
    """Build, cache, align, and combine structural component masks."""

    _TECHNOLOGY_DIMS = (
        "set_technologies",
        "set_conversion_technologies",
        "set_storage_technologies",
        "set_transport_technologies",
        "set_retrofitting_technologies",
    )
    _LOCATION_DIMS = ("set_location", "set_nodes", "set_edges")

    def __init__(self) -> None:
        self._masks: dict[str, xr.DataArray] = {}
        self._types: dict[str, type[GenericMask]] = {}

    def reset(self) -> None:
        """Forget all masks (new model construction)."""
        self._masks.clear()
        self._types.clear()

    def add(self, mask_type: type[GenericMask], owner: "ModelConstructor") -> None:
        """Build ``mask_type`` with the build context ``owner`` and store it.

        The construction service calls this through the model's
        :class:`~zen_garden.model.lazy_build.LazyBuilder`, so a mask that
        another mask reads with ``m.mask(X)`` is built first.

        Raises:
            ValueError: If a different mask class with the same name was added.
        """
        existing = self._types.get(mask_type.name)
        if existing is not None and existing is not mask_type:
            raise ValueError(
                f"Multiple mask classes define {mask_type.name!r}: "
                f"{existing.__name__} and {mask_type.__name__}"
            )
        self._types[mask_type.name] = mask_type
        self._masks[mask_type.name] = mask_type.build(owner)

    def __getitem__(self, mask: str | type[GenericMask]) -> xr.DataArray:
        """Return a previously constructed canonical mask."""
        name = mask if isinstance(mask, str) else mask.name
        try:
            return self._masks[name]
        except KeyError as error:
            raise KeyError(f"Mask {name!r} has not been constructed") from error

    def combine_for_indices(
        self,
        masks: Sequence[type[GenericMask]],
        structural_mask: xr.DataArray,
    ) -> xr.DataArray | None:
        """Align masks to a component index and combine them with logical AND."""
        if not masks:
            return None
        return self._combine(masks, structural_mask)

    def combine_for_constraint(
        self,
        masks: Sequence[type[GenericMask]],
        constraint: Any,
    ) -> xr.DataArray | None:
        """Align masks to a Linopy constraint and combine them with AND."""
        if not masks:
            return None
        target = constraint.rhs
        return self._combine(masks, target)

    def project_onto(self, mask: xr.DataArray, target: xr.DataArray) -> xr.DataArray:
        """Align any boolean mask (e.g. a structural mask) to a target array.

        Entries of the target that the mask does not cover are ``False``.
        """
        return self._project(mask, target)

    def _combine(
        self,
        masks: Iterable[type[GenericMask]],
        target: xr.DataArray,
    ) -> xr.DataArray:
        combined = xr.full_like(target, True, dtype=bool)
        for mask_type in masks:
            projected = self._project(self[mask_type], target)
            combined &= projected
        return combined

    def _project(self, mask: xr.DataArray, target: xr.DataArray) -> xr.DataArray:
        """Project canonical technology/location dimensions onto a target array."""
        rename: dict[str, str] = {}
        self._add_alias_rename(
            mask, target, "set_technologies", self._TECHNOLOGY_DIMS, rename
        )
        self._add_alias_rename(
            mask, target, "set_location", self._LOCATION_DIMS, rename
        )
        projected = mask.rename(rename)

        unexpected = set(projected.dims).difference(target.dims)
        if unexpected:
            names = ", ".join(sorted(str(name) for name in unexpected))
            raise ValueError(
                f"Mask dimensions {names} cannot be projected onto "
                f"target dimensions {tuple(target.dims)}"
            )
        indexers = {
            dim: target.coords[dim] for dim in projected.dims if dim in target.coords
        }
        projected = projected.reindex(indexers, fill_value=False)
        return projected.broadcast_like(target).astype(bool)

    @staticmethod
    def _add_alias_rename(
        mask: xr.DataArray,
        target: xr.DataArray,
        canonical: str,
        aliases: tuple[str, ...],
        rename: dict[str, str],
    ) -> None:
        if canonical not in mask.dims or canonical in target.dims:
            return
        candidates = [name for name in aliases if name in target.dims]
        if len(candidates) != 1:
            raise ValueError(
                f"Cannot map canonical mask dimension {canonical!r} to "
                f"target dimensions {tuple(target.dims)}"
            )
        rename[canonical] = candidates[0]

    def log_reduction(self, name: str, mask: xr.DataArray) -> None:
        """Log the number of active entries in a resolved component mask."""
        active = int(mask.sum().item())
        logger.debug("Mask %s retains %d/%d entries", name, active, mask.size)
