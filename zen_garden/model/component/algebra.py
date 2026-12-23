"""Small algebra helpers for writing expressions and constraints.

The helpers hide the linopy and xarray options that every component would
otherwise repeat, and give each of them one documented rule:

* :func:`combine` adds terms that live on different coordinates. A term that
  does not exist at a coordinate counts as zero (outer join).
* :func:`align_to` brings a parameter or mask onto the coordinates of an
  expression or variable (the coordinates of ``like`` win).
* :func:`normalize_constant` sums the constant over linopy's internal
  ``_term`` dimension, so expressions with a constant can be merged.
* :func:`align_and_mask` applies a Boolean mask to an expression, variable or
  array on the coordinates of that object.
* :func:`map_and_expand` selects and renames a dimension through a named
  pandas mapping (e.g. from operation to yearly time steps).

Example::

    lhs = combine(m.var(Capacity), -m.expr(SurvivingCapacityAdditions))
    return lhs == align_to(m.param(ExistingCapacities), lhs, fill=None)

The framework helpers at the end (:func:`validate_component_indices`,
:func:`transpose_linear_expression`, :func:`transpose_constraint`) check and
order the dimensions of a built component.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any

import linopy as lp
import pandas as pd
import xarray as xr
from linopy import Variable
from linopy.constraints import Constraint
from linopy.expressions import LinearExpression

__all__ = [
    "align_and_mask",
    "align_to",
    "combine",
    "coordinates_of",
    "map_and_expand",
    "normalize_constant",
    "transpose_constraint",
    "transpose_linear_expression",
    "validate_component_indices",
]


def combine(*terms: LinearExpression | Variable) -> LinearExpression:
    """Return the sum of ``terms``, with missing terms counted as zero.

    Terms may be defined over different coordinates of the same dimensions;
    the result is defined on the union of them (outer join). Coordinates that
    two terms share must agree (``compat="broadcast_equals"``).

    Args:
        terms: Linear expressions or variables, at least one.

    Returns:
        One linear expression with all terms.
    """
    if not terms:
        raise ValueError("combine() needs at least one term")
    expressions = [1 * term if isinstance(term, Variable) else term for term in terms]
    if len(expressions) == 1:
        return expressions[0]
    return lp.merge(
        expressions,
        compat="broadcast_equals",
        join="outer",
        cls=LinearExpression,
    )


def coordinates_of(like: LinearExpression | Variable | xr.DataArray) -> xr.DataArray:
    """Return a data array that carries the coordinates of ``like``."""
    if isinstance(like, Variable):
        return like.lower
    if isinstance(like, LinearExpression):
        return like.const
    if isinstance(like, xr.DataArray):
        return like
    raise TypeError(
        "like must be a Variable, LinearExpression or DataArray, "
        f"not {type(like).__name__}"
    )


def align_to(
    data: xr.DataArray,
    like: LinearExpression | Variable | xr.DataArray,
    fill: Any = 0.0,
) -> xr.DataArray:
    """Return ``data`` on the coordinates of ``like``.

    Coordinates of ``data`` that ``like`` lacks are dropped; dimensions of
    ``like`` that ``data`` lacks are broadcast. Coordinates of ``like`` that
    ``data`` lacks get ``fill``.

    Use ``fill=None`` for a right-hand side that must be complete: linopy
    turns a missing (NaN) right-hand side into 0 without notice, so a
    constraint ``lhs == align_to(param, lhs, fill=None)`` raises instead.

    Args:
        data: Parameter values or a Boolean mask.
        like: The expression, variable or array whose coordinates win.
        fill: Value for missing coordinates, or ``None`` to raise when
            ``data`` lacks coordinates of ``like``. A Boolean ``fill`` returns
            a Boolean array (for masks).

    Returns:
        The aligned data array.

    Raises:
        ValueError: If ``fill`` is ``None`` and coordinates are missing.
    """
    reference = coordinates_of(like)
    aligned = xr.align(data, reference, join="right")[0].broadcast_like(reference)
    if fill is None:
        _require_coordinates(data, reference)
        return aligned
    aligned = aligned.fillna(fill)
    if isinstance(fill, bool):
        aligned = aligned.astype(bool)
    return aligned


def _require_coordinates(data: xr.DataArray, reference: xr.DataArray) -> None:
    """Raise if ``data`` lacks coordinates of ``reference`` on shared dims."""
    missing = {
        dimension: reference.indexes[dimension].difference(data.indexes[dimension])
        for dimension in data.dims
        if dimension in reference.indexes and dimension in data.indexes
    }
    missing = {
        dimension: values for dimension, values in missing.items() if len(values)
    }
    if missing:
        details = ", ".join(
            f"{dimension}: {list(values[:5])!r}"
            for dimension, values in missing.items()
        )
        raise ValueError(
            f"{data.name or 'data'!s} lacks coordinates of the expression "
            f"({details}). Pass fill=... to align_to if filling is intended."
        )


def normalize_constant(expression: Any) -> Any:
    """Sum the constant of a linear expression over the ``_term`` dimension.

    Multiplying an expression that has a constant by an array can leave the
    constant indexed by ``_term``. Linopy cannot merge such expressions with
    others. Any other object is returned unchanged.
    """
    if not isinstance(expression, LinearExpression):
        return expression
    if "_term" not in expression.const.dims:
        return expression
    return LinearExpression(
        expression.data.assign(const=expression.const.sum("_term")),
        expression.model,
    )


def map_and_expand(array, mapping: pd.Series):
    """Select and expand ``array`` using a named pandas mapping."""
    if isinstance(mapping.index, pd.MultiIndex):
        indexer = mapping.to_xarray()
        valid = indexer.notnull()
        safe_indexer = indexer.fillna(0).astype(int)
        return array.sel({mapping.name: safe_indexer}).where(valid)
    mapped = array.sel({mapping.name: mapping.values})
    mapped = mapped.rename({mapping.name: mapping.index.name})
    return mapped.assign_coords({mapping.index.name: mapping.index})


def align_and_mask(expression, mask):
    """Align a Boolean mask to an expression and apply it."""
    if isinstance(expression, xr.DataArray):
        aligner = expression
    elif isinstance(expression, Variable):
        aligner = expression.lower
    else:
        aligner = expression.const
    aligned_mask = xr.align(mask, aligner, join="right")[0]
    return expression.where(aligned_mask)


# Framework helpers -----------------------------------------------------------


def validate_component_indices(
    name: str, expected: tuple[str, ...], component: Any
) -> None:
    """Validate a model component's public dimensions against its declaration.

    Linopy's private ``_term`` dimension stores the terms of a linear
    expression and is not part of the mathematical index domain.

    Args:
        name: Registered expression or constraint name.
        expected: Declared public indices.
        component: Constructed Linopy or xarray object exposing ``dims``.

    Raises:
        ValueError: If the constructed public dimensions differ from the
            declaration.
    """
    dimensions = (
        component.vars.dims if isinstance(component, Constraint) else component.dims
    )
    actual = tuple(index for index in dimensions if index != "_term")
    if actual != expected:
        raise ValueError(
            f"{name!r} declares indices {expected!r}, but constructs {actual!r}"
        )


def transpose_linear_expression(
    expression: LinearExpression, dimensions: Sequence[Hashable]
) -> LinearExpression:
    """Return a linear expression with a deterministic dimension order."""
    data = xr.Dataset(
        {
            name: array.transpose(
                *[dimension for dimension in dimensions if dimension in array.dims],
                *[dimension for dimension in array.dims if dimension not in dimensions],
            )
            for name, array in expression.data.data_vars.items()
        }
    )
    transposed = LinearExpression(data, expression.model)
    # Linopy's constructor broadcasts the Dataset and restores its global
    # dimension order. The individual arrays are already valid and aligned, so
    # retain their requested public order after constructor validation.
    transposed._data = data
    return transposed


def transpose_constraint(
    constraint: Constraint, dimensions: Sequence[Hashable]
) -> Constraint:
    """Return a constraint with a deterministic public dimension order."""
    data = xr.Dataset(
        {
            name: array.transpose(
                *[dimension for dimension in dimensions if dimension in array.dims],
                *[dimension for dimension in array.dims if dimension not in dimensions],
            )
            for name, array in constraint.data.data_vars.items()
        }
    )
    constraint._data = data
    return constraint
