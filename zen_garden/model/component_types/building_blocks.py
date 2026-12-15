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

from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from zen_garden.model.component_types.mask import GenericMask
    from zen_garden.model.component_types.set import GenericRelationSet


def is_abstract_component(cls: type) -> bool:
    """Return whether ``cls`` declares itself abstract in its own class body."""
    return bool(cls.__dict__.get("_abstract_component", False))


def _require_own(cls: type, attribute: str) -> Any:
    """Return an attribute that must be declared in the class body itself."""
    if attribute not in cls.__dict__:
        raise TypeError(f"{cls.__name__} must define {attribute!r}")
    return cls.__dict__[attribute]


def _is_relation_class(value: object) -> bool:
    from zen_garden.model.component_types.set import GenericRelationSet

    return isinstance(value, type) and issubclass(value, GenericRelationSet)


class HasIndices:
    """Declare the sets a component is defined over.

    ``indices`` is a tuple of set names, required in the class body of every
    concrete component, without duplicates. Use ``()`` for a scalar component.
    """

    indices: ClassVar[tuple[str, ...]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        indices = _require_own(cls, "indices")
        if not isinstance(indices, tuple):
            raise TypeError(f"{cls.__name__}.indices must be a tuple")
        if not all(isinstance(index, str) and index for index in indices):
            raise TypeError(f"{cls.__name__}.indices must contain non-empty set names")
        if len(set(indices)) != len(indices):
            raise TypeError(f"{cls.__name__}.indices must not contain duplicates")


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
        from zen_garden.model.component_types.mask import GenericMask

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

    ``symbol`` is a non-empty string. It is required in the class body unless
    the ``Generic*`` class sets ``_symbol_required = False`` (expressions, until
    all of them have a symbol).
    """

    symbol: ClassVar[str]
    _symbol_required: ClassVar[bool] = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        if "symbol" not in cls.__dict__:
            if cls._symbol_required:
                raise TypeError(f"{cls.__name__} must define 'symbol'")
            return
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
    """Declare the formulation hook: ``define(m)`` or the legacy hook.

    ``define`` is a ``@staticmethod`` that receives the model view ``m``
    (:mod:`zen_garden.model.model_view`). Until every component is migrated,
    a component may instead implement the legacy hook named by the
    ``Generic*`` class in ``_legacy_hook`` (e.g. ``get_constraint``), which
    receives the model constructor. A concrete component implements exactly
    one of the two.
    """

    _legacy_hook: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        owner = next(
            (klass for klass in cls.__mro__ if "define" in klass.__dict__), None
        )
        has_define = owner is not None
        if has_define and not isinstance(owner.__dict__["define"], staticmethod):
            raise TypeError(f"{cls.__name__}.define must be a @staticmethod")
        legacy = getattr(cls, cls._legacy_hook)
        has_legacy = not getattr(legacy, "__isabstractmethod__", False)
        if has_define and has_legacy:
            raise TypeError(
                f"{cls.__name__} must define either define(m) or "
                f"{cls._legacy_hook}(), not both"
            )
        if not has_define and not has_legacy:
            raise TypeError(f"{cls.__name__} must define define(m)")


class HasFormulation:
    """Declare the mathematical formulation of a constraint or expression.

    ``formulation`` is a raw LaTeX string that references components with the
    placeholders of :mod:`zen_garden.model.notation` (``\\sym{capacity}``).
    Only the mathematical core is written: the domain clause, and for
    expressions the defined symbol, are generated. When a component has both
    ``define(m)`` and ``formulation``, the components read in code and the
    components referenced in the formulation must match (checked in
    ``build``).
    """

    formulation: ClassVar[str | None] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        formulation = cls.formulation
        if formulation is not None and (
            not isinstance(formulation, str) or not formulation.strip()
        ):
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
