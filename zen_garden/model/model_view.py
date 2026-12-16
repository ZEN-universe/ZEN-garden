"""The model view ``m`` that ``define(m)`` hooks read the model through.

A component writes its formulation in a static ``define`` hook::

    class StorageLevelMaxConstraint(GenericConstraint):
        indices = ("set_storage_technologies", "set_nodes", "set_years",
                   "set_representative_hours_storage")

        @staticmethod
        def define(m):
            return m.var(StorageLevel) <= m.var(CapacityEnergy, restrict=True)

``m`` hides the registries behind one small interface:

* ``m.var(X)``, ``m.param(X)``, ``m.expr(X)``, ``m.mask(X)`` return the built
  component ``X`` (a class or its name) and explain clearly why a component
  is not available. A parameter, expression or mask that has not been built
  yet is built on this first read (:mod:`zen_garden.model.lazy_build`), so
  components need not list what they read.
* ``restrict=True`` restricts the result to the caller's ``indices``: a
  dimension ``d`` of ``X`` for which the caller has a subset ``c`` of ``d`` is
  selected to the members of ``c`` and renamed to ``c``.
* ``m.expr(X, default=0)`` returns ``0`` when ``X`` was skipped because an
  index set is empty or ``should_construct()`` returned False.
* ``m.sets``, ``m.config``, ``m.time_steps`` and ``m.relation(R)`` give the
  sets, the configuration, the time steps and relation masks.
* ``m.template(X)`` gives zeros on the coordinates of variable ``X``, for
  broadcasting; it is not recorded as a read.
* ``m.reads`` records the components a hook read, in order.

Shared helper functions take ``m`` too and call :func:`as_view` on it, so they
also accept a ``ModelConstructor`` (from ``should_construct``).

Hooks are typed with :class:`ModelViewProtocol`, so tests can pass a light
fake view without building a model.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import xarray as xr

if TYPE_CHECKING:
    from linopy import Variable
    from linopy.expressions import LinearExpression

    from zen_garden.model.constructor import ModelConstructor
    from zen_garden.model.registries.set_registry import SetRegistry


@runtime_checkable
class ModelViewProtocol(Protocol):
    """What a ``define(m)`` hook may use.

    ``model_constructor`` is an escape hatch for helper functions that still
    take the build context (e.g. ``technology.diffusion``); it goes away once
    those helpers take ``m``.
    """

    reads: list[Any]
    model_constructor: Any

    def var(self, variable: Any, *, restrict: bool = False) -> Variable: ...

    def param(self, parameter: Any, *, restrict: bool = False) -> xr.DataArray: ...

    def expr(
        self, expression: Any, *, restrict: bool = False, default: Any = None
    ) -> LinearExpression | xr.DataArray | Any: ...

    def mask(self, mask: Any) -> xr.DataArray: ...

    def template(self, variable: Any) -> xr.DataArray: ...

    def relation(
        self, relation: Any, dimensions: Sequence[Any] | None = None
    ) -> xr.DataArray: ...

    @property
    def sets(self) -> SetRegistry: ...

    @property
    def config(self) -> Any: ...

    @property
    def time_steps(self) -> Any: ...


def _name(key: Any) -> str:
    return key if isinstance(key, str) else key.name


class ModelView:
    """Read access to the model for the ``define(m)`` hook of one component.

    Args:
        model_constructor: Build context of the component's element type.
        component: The component whose hook runs; needed for
            ``restrict=True`` and for error messages.
    """

    def __init__(
        self, model_constructor: ModelConstructor, component: type | None = None
    ) -> None:
        self.model_constructor = model_constructor
        self.component = component
        self.reads: list[Any] = []
        self._model = model_constructor.optimization_model

    # Components ------------------------------------------------------------

    def var(self, variable: Any, *, restrict: bool = False) -> Variable:
        """Return a variable. Variables are built before every hook runs."""
        name = _name(variable)
        try:
            value = self._model.variables[variable]
        except KeyError as error:
            raise KeyError(
                f"{self._caller}: variable {name!r} is not registered. Is it "
                "declared in the variables of an element type?"
            ) from error
        self._record(variable)
        return self._restrict(value) if restrict else value

    def param(self, parameter: Any, *, restrict: bool = False) -> xr.DataArray:
        """Return the values of a parameter, building it first if needed."""
        name = _name(parameter)
        self._model.builder.require("parameter", name)
        try:
            value = self._model.parameters[parameter]
        except (AttributeError, KeyError) as error:
            raise KeyError(
                f"{self._caller}: parameter {name!r} is not registered. Is it "
                "declared in the parameters of an element type?"
            ) from error
        self._record(parameter)
        return self._restrict(value) if restrict else value

    def expr(
        self, expression: Any, *, restrict: bool = False, default: Any = None
    ) -> Any:
        """Return an expression, or ``default`` if it was skipped.

        An expression that has not been built yet is built now.

        Args:
            expression: Expression class or name.
            restrict: Restrict the result to the caller's indices.
            default: Returned (e.g. ``0``) when the expression was skipped
                because an index set is empty or ``should_construct()``
                returned False. Without it, a skipped expression raises.

        Raises:
            KeyError: If the expression was skipped and no default is given,
                or if no element type declares it.
            ValueError: If expressions read each other in a cycle.
        """
        registry = self._model.expressions
        name = _name(expression)
        self._record(expression)
        self._model.builder.require("expression", name)
        if expression in registry:
            value = registry[expression]
            return self._restrict(value) if restrict else value
        if name in registry.skipped:
            if default is not None:
                return default
            raise KeyError(
                f"{self._caller}: expression {name!r} was skipped because "
                f"{registry.skipped[name]}. Pass default=0 to m.expr() if a "
                "missing expression counts as zero."
            )
        raise KeyError(
            f"{self._caller}: expression {name!r} is not registered. Is it "
            "declared in the expressions of an element type?"
        )

    def mask(self, mask: Any) -> xr.DataArray:
        """Return a mask, building it first if needed.

        A mask class that no component lists in its ``masks`` (for example
        one that only other masks read) is built with the caller's element
        type as build context.
        """
        build = None
        if isinstance(mask, type):
            masks, owner = self._model.masks, self.model_constructor
            build = functools.partial(masks.add, mask, owner)
        self._model.builder.require("mask", _name(mask), build)
        return self._model.masks[mask]

    def template(self, variable: Any) -> xr.DataArray:
        """Return zeros on the coordinates of a variable, for broadcasting.

        Unlike :meth:`var`, this is not recorded as a read: it gives only the
        shape of ``variable``, not its values.
        """
        return xr.zeros_like(self._model.variables[variable].lower)

    def relation(
        self, relation: Any, dimensions: Sequence[Any] | None = None
    ) -> xr.DataArray:
        """Return the Boolean mask of a relation, optionally on subset domains."""
        return self._model.sets.relation_mask(relation, dimensions)

    # Context -----------------------------------------------------------------

    @property
    def sets(self) -> SetRegistry:
        """The set registry: ``m.sets[SetNodes]`` returns the members."""
        return self._model.sets

    @property
    def config(self) -> Any:
        """The model configuration."""
        return self.model_constructor.config

    @property
    def time_steps(self) -> Any:
        """The time-step mappings of the model."""
        return self.model_constructor.time_steps

    # Helpers -----------------------------------------------------------------

    @property
    def _caller(self) -> str:
        return self.component.__name__ if self.component is not None else "define(m)"

    def _record(self, key: Any) -> None:
        if key not in self.reads:
            self.reads.append(key)

    def _restrict(self, value: Any) -> Any:
        """Select ``value`` to the caller's index sets and rename subsets.

        For each dimension ``d`` of ``value``: if the caller has ``d`` among
        its indices, select the members of ``d``; otherwise, if exactly one
        caller index ``c`` is a subset of ``d``, select the members of ``c``
        and rename ``d`` to ``c``. Other dimensions stay as they are.
        """
        if self.component is None:
            raise ValueError("restrict=True needs the calling component")
        indices = self.component.indices
        sets = self._model.sets
        selection: dict[str, Any] = {}
        renames: dict[str, str] = {}
        for dimension in value.dims:
            if dimension == "_term" or dimension not in sets:
                continue
            if dimension in indices:
                selection[dimension] = list(sets[dimension].members)
                continue
            candidates = [
                index
                for index in indices
                if index not in value.dims
                and index in sets
                and sets.is_subset(index, dimension)
            ]
            if len(candidates) > 1:
                raise ValueError(
                    f"{self._caller}: restrict=True is ambiguous for dimension "
                    f"{dimension!r}; the indices {candidates!r} are all subsets "
                    "of it. Select and rename explicitly."
                )
            if candidates:
                selection[dimension] = list(sets[candidates[0]].members)
                renames[dimension] = candidates[0]
        try:
            restricted = value.sel(selection) if selection else value
        except KeyError as error:
            raise KeyError(
                f"{self._caller}: restrict=True selects members that the "
                f"component does not have: {error}"
            ) from error
        return restricted.rename(renames) if renames else restricted


def as_view(context: Any) -> ModelView:
    """Return ``context`` if it is a model view, else a view on it.

    Shared helper functions accept either the ``m`` of a ``define(m)`` hook,
    whose reads they then record, or a ``ModelConstructor`` (from
    ``should_construct``).
    """
    if isinstance(context, ModelView):
        return context
    return ModelView(context)


def call_hook(component: type, model_constructor: ModelConstructor):
    """Run ``component.define(m)`` on a fresh view and check its reads.

    With a ``formulation``, the components read in code must be exactly those
    referenced in the formulation (:func:`check_reads`).
    """
    view = ModelView(model_constructor, component)
    value = component.define(view)
    check_reads(component, view.reads)
    return value


def check_reads(component: type, reads: Sequence[Any]) -> None:
    """Raise if code reads and formulation references of a component differ.

    Raises:
        ValueError: Naming the components that are read but not in the
            formulation, and those in the formulation but not read.
    """
    from zen_garden.model.notation import referenced_components

    referenced = set(referenced_components(component.formulation))
    read = {_name(key) for key in reads}
    not_documented = sorted(read - referenced)
    not_read = sorted(referenced - read)
    if not_documented or not_read:
        raise ValueError(
            f"{component.__name__}: code and formulation differ. Read in "
            f"define(m) but not in the formulation: {not_documented}; in the "
            f"formulation but not read: {not_read}."
        )
