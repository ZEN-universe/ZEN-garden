"""Building blocks for component declarations: one small mixin per field.

Every model component is a class that *declares* its properties as class
attributes (``indices``, ``masks``, ``unit_category`` ...). The same field must
mean the same thing and be checked the same way wherever it occurs, but not
every component type has every field (parameters have units but no masks,
constraints have masks but no units). Each field is therefore declared and
validated by exactly one mixin below, and each ``Generic*`` base class combines
the mixins that fit it::

    class GenericVariable(
        HasIndices, HasIndexRelations, HasMaskDefault, HasUnit, HasSymbol,
        GenericComponent,
    ): ...

Pattern rules (enforced by ``tests/unit_tests/test_building_blocks.py``):

* Mixins are plain classes. They do not inherit from ``GenericComponent``
  (only ``HasMaskDefault`` extends ``HasMasks``), so they can be tested alone.
* ``GenericComponent`` is always the last base class of a ``Generic*`` class.
* Every ``__init_subclass__`` calls ``super().__init_subclass__(**kwargs)``
  first, so ``GenericComponent``'s checks (``name``, ``doc``, no ``build``
  override) run before the field checks. It then returns early for abstract
  classes (``_abstract_component = True`` in the class body).
* Error messages use ``cls.__name__``; a mixin only touches its own field and
  contains no build logic.
"""

from __future__ import annotations

import os
import sys
import warnings
from collections.abc import Callable
from types import FrameType
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from zen_garden.model.component.mask.mask import GenericMask
    from zen_garden.model.component.set.set import GenericRelationSet


def is_abstract_component(cls: type) -> bool:
    """Return whether ``cls`` declares itself abstract in its own class body."""
    return bool(cls.__dict__.get("_abstract_component", False))


def _require_own(cls: type, attribute: str) -> Any:
    """Return an attribute that must be declared in the class body itself."""
    if attribute not in cls.__dict__:
        raise TypeError(f"{cls.__name__} must define {attribute!r}")
    return cls.__dict__[attribute]


def _is_relation_class(value: object) -> bool:
    from zen_garden.model.component.set.set import GenericRelationSet

    return isinstance(value, type) and issubclass(value, GenericRelationSet)


class HasIndices:
    """Declare the sets a component is defined over.

    ``indices`` is a tuple of set classes (``GenericDomainSet`` or
    ``GenericIndex`` subclasses), required in the class body of every concrete
    component, without duplicates. Use ``()`` for a scalar component. The
    classes are replaced by their names when the class is created, so
    ``cls.indices`` is always a tuple of set names. Set names given as strings
    are still accepted, but deprecated.
    """

    # Declared as set classes and replaced by their names in __init_subclass__,
    # so every reader sees a tuple of str. A type checker cannot express the
    # two forms of one class attribute, hence the loose element type.
    indices: ClassVar[tuple[Any, ...]]
    # The declared set classes, for set metadata such as ``input_index``.
    _index_classes: ClassVar[tuple[type[HasSetNotation], ...]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        indices = _require_own(cls, "indices")
        if not isinstance(indices, tuple):
            raise TypeError(f"{cls.__name__}.indices must be a tuple")
        names = tuple(_index_name(cls, index) for index in indices)
        if len(set(names)) != len(names):
            raise TypeError(f"{cls.__name__}.indices must not contain duplicates")
        cls.indices = names
        cls._index_classes = tuple(
            index
            for index in indices
            if isinstance(index, type) and issubclass(index, HasSetNotation)
        )


def _stacklevel_outside_this_package() -> int:
    """Return the ``warnings`` stacklevel of the class definition.

    Counted from the caller of this function: the first frame outside the
    component framework modules (whose ``__init_subclass__`` chain varies in
    depth) and outside frozen modules (``abc.ABCMeta.__new__``).
    """
    frame: FrameType | None = sys._getframe(1)
    level = 1
    while frame is not None:
        filename = frame.f_code.co_filename
        if not (filename.startswith("<frozen") or _is_framework_file(filename)):
            break
        frame = frame.f_back
        level += 1
    return level


def _is_framework_file(filename: str) -> bool:
    """Return whether ``filename`` defines the component framework.

    These are the modules directly in ``model/component`` and the base modules
    ``model/component/<kind>/<kind>.py``. The model components in
    ``model/component/<kind>/<element>/`` are not part of the framework.
    """
    package = os.path.dirname(os.path.abspath(__file__))
    directory, name = os.path.split(os.path.abspath(filename))
    if directory == package:
        return True
    parent, kind = os.path.split(directory)
    return parent == package and name == f"{kind}.py"


def _index_name(cls: type, index: object) -> str:
    """Return the set name of one ``indices`` entry of ``cls``."""
    if isinstance(index, type) and issubclass(index, HasSetNotation):
        return index.name
    if isinstance(index, str) and index:
        warnings.warn(
            f"{cls.__name__}.indices names the set {index!r} as a string; "
            "declare the set class instead",
            DeprecationWarning,
            stacklevel=_stacklevel_outside_this_package(),
        )
        return index
    raise TypeError(
        f"{cls.__name__}.indices must contain set classes (GenericDomainSet or "
        f"GenericIndex), got {index!r}"
    )


class HasIndexRelations:
    """Declare which sparse relations reduce the cross product of ``indices``.

    The relations applied to a component are::

        (default relations that fit the indices, if apply_default_relations)
        + index_relations - exclude_relations

    A default relation is a ``GenericRelationSet`` with ``apply_by_default =
    True``, e.g. "technology h exists at location p". ``index_relations`` adds
    further relations, ``exclude_relations`` is the explicit opt-out of a
    default. ``apply_default_relations`` is set once by the ``Generic*`` class
    (``False`` for constraints), never by a concrete component.
    """

    index_relations: ClassVar[tuple[type[GenericRelationSet], ...]] = ()
    exclude_relations: ClassVar[tuple[type[GenericRelationSet], ...]] = ()
    apply_default_relations: ClassVar[bool] = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        if "apply_default_relations" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} must not set apply_default_relations; use "
                "index_relations or exclude_relations instead"
            )
        for attribute in ("index_relations", "exclude_relations"):
            relations = getattr(cls, attribute)
            if not isinstance(relations, tuple) or not all(
                _is_relation_class(relation) for relation in relations
            ):
                raise TypeError(
                    f"{cls.__name__}.{attribute} must be a tuple of "
                    "GenericRelationSet classes"
                )
            if len(set(relations)) != len(relations):
                raise TypeError(
                    f"{cls.__name__}.{attribute} must not contain duplicates"
                )
        overlap = set(cls.index_relations) & set(cls.exclude_relations)
        if overlap:
            names = sorted(relation.__name__ for relation in overlap)
            raise TypeError(
                f"{cls.__name__} both adds and excludes the relations {names}"
            )


class HasMasks:
    """Declare data-dependent masks: valid entries that are not built.

    ``masks`` is a tuple of ``GenericMask`` classes. Masks are inherited: a
    subclass applies the masks of its base classes plus its own.
    """

    masks: ClassVar[tuple[type[GenericMask], ...]] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        from zen_garden.model.component.mask.mask import GenericMask

        own = cls.__dict__.get("masks", ())
        if not isinstance(own, tuple):
            raise TypeError(f"{cls.__name__}.masks must be a tuple")
        inherited = [
            mask for base in cls.__bases__ for mask in getattr(base, "masks", ())
        ]
        masks = tuple(dict.fromkeys([*inherited, *own]))
        if not all(
            isinstance(mask, type) and issubclass(mask, GenericMask) for mask in masks
        ):
            raise TypeError(f"{cls.__name__}.masks must contain GenericMask classes")
        cls.masks = masks


class HasMaskDefault(HasMasks):
    """Declare the value of masked entries when results are read back.

    ``mask_default_value`` must be set exactly when the component has masks.
    Only ``0.0`` is supported for now.
    """

    mask_default_value: ClassVar[float | None] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        value = cls.mask_default_value
        if value not in (None, 0.0):
            raise TypeError(
                f"{cls.__name__}.mask_default_value currently supports only 0.0"
            )
        if cls.masks and value is None:
            raise TypeError(
                f"{cls.__name__} must declare mask_default_value when using masks"
            )
        if not cls.masks and value is not None:
            raise TypeError(
                f"{cls.__name__} declares mask_default_value without any masks"
            )


class HasUnit:
    """Declare the physical dimension as a mapping of base dimension to exponent.

    ``unit_category`` is required in the class body of every concrete component,
    e.g. ``{"energy_quantity": 1, "time": -1}``; use ``{}`` for dimensionless.
    """

    unit_category: ClassVar[dict[str, int]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        unit_category = _require_own(cls, "unit_category")
        if not isinstance(unit_category, dict) or not all(
            isinstance(dimension, str)
            and isinstance(exponent, int)
            and not isinstance(exponent, bool)
            for dimension, exponent in unit_category.items()
        ):
            raise TypeError(
                f"{cls.__name__}.unit_category must map dimensions to integers"
            )


class HasSymbol:
    """Declare the LaTeX symbol of a component.

    ``symbol`` is a non-empty string, required in the class body.
    """

    symbol: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        if "symbol" not in cls.__dict__:
            raise TypeError(f"{cls.__name__} must define 'symbol'")
        symbol = cls.__dict__["symbol"]
        if not isinstance(symbol, str) or not symbol.strip():
            raise TypeError(f"{cls.__name__}.symbol must be a non-empty string")


class HasSetNotation:
    """Declare how a set and its index are written in formulas.

    ``index_symbol`` is the index letter (``n``) and ``set_symbol`` the set
    (``\\mathcal{N}``). A subset (``subset_of``) inherits the index letter of
    its parent unless it declares its own; ``set_symbol`` is always required.
    ``symbol`` is derived as ``index_symbol \\in set_symbol`` for display and
    must not be declared.
    """

    name: ClassVar[str]
    index_symbol: ClassVar[str]
    set_symbol: ClassVar[str]
    symbol: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        if "symbol" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} must declare index_symbol and set_symbol "
                "instead of symbol"
            )
        if "index_symbol" not in cls.__dict__:
            parent = getattr(cls, "subset_of", None)
            if parent is None:
                raise TypeError(f"{cls.__name__} must define 'index_symbol'")
            inherited = getattr(parent, "index_symbol", None)
            if not isinstance(inherited, str):
                raise TypeError(
                    f"{cls.__name__}.subset_of must be a set class with an "
                    "index_symbol"
                )
            cls.index_symbol = inherited
        for attribute in ("index_symbol", "set_symbol"):
            value = getattr(cls, attribute, None)
            if not isinstance(value, str) or not value.strip():
                raise TypeError(
                    f"{cls.__name__}.{attribute} must be a non-empty string"
                )
        _require_own(cls, "set_symbol")
        cls.symbol = rf"{cls.index_symbol} \in {cls.set_symbol}"


class HasDefine:
    """Declare the formulation hook ``define(m)``.

    ``define`` is a ``@staticmethod`` that receives the model view ``m``
    (:mod:`zen_garden.model.model_view`) and returns the component's value.
    Every concrete component defines it, in its own body or in a base class.
    """

    # Declared for type checkers only: a value here would satisfy the check
    # below for every subclass.
    define: ClassVar[Callable[..., Any]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        owner = next(
            (klass for klass in cls.__mro__ if "define" in klass.__dict__), None
        )
        if owner is None:
            raise TypeError(f"{cls.__name__} must define define(m)")
        if not isinstance(owner.__dict__["define"], staticmethod):
            raise TypeError(f"{cls.__name__}.define must be a @staticmethod")


class HasFormulation:
    """Declare the mathematical formulation of a constraint or expression.

    ``formulation`` is a raw LaTeX string that references components with the
    placeholders of :mod:`zen_garden.model.notation` (``\\sym{capacity}``).
    Only the mathematical core is written: the domain clause, and for
    expressions the defined symbol, are generated. The components read in
    ``define(m)`` and the components referenced in the formulation must match
    (checked in ``build``).
    """

    formulation: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        formulation = getattr(cls, "formulation", None)
        if formulation is None:
            raise TypeError(f"{cls.__name__} must define 'formulation'")
        if not isinstance(formulation, str) or not formulation.strip():
            raise TypeError(f"{cls.__name__}.formulation must be a non-empty string")


MIXINS: tuple[type, ...] = (
    HasIndices,
    HasIndexRelations,
    HasMasks,
    HasMaskDefault,
    HasUnit,
    HasSymbol,
    HasSetNotation,
    HasDefine,
    HasFormulation,
)
