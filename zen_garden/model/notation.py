"""Mathematical notation of the model components.

Every symbol is declared exactly once, on its component:

* a domain set or structural index declares ``index_symbol`` (``n``) and
  ``set_symbol`` (``\\mathcal{N}``);
* a parameter, variable or expression declares its base ``symbol`` without
  subscripts (``F^{\\mathrm{imp}}``).

Subscripts and "for all" clauses are generated from ``indices``, so they can
no longer drift from the code. Formulations reference components by name
with three placeholders, resolved by :meth:`Notation.resolve`:

=================================  ===========================================
``\\sym{capacity}``                 ``K_{h,p,y}``: symbol with its indices
``\\sym[h,p,y-1]{capacity}``        ``K_{h,p,y-1}``: explicit subscripts
``\\sym[]{capacity}``               ``K``: base symbol only
``\\idx{set_nodes}``                ``n``: index letter of a set
``\\set{set_storage_technologies}`` ``\\mathcal{H}^{\\mathrm{stor}}``
=================================  ===========================================

Rendering looks up sets and components by name, so it is done by a
:class:`Notation` object that holds those lookup tables
(``Notation.for_model()`` for the model). The module functions only parse
strings (:func:`split_subscript`, :func:`superscript_words`,
:func:`referenced_components`).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

# Words allowed in superscripts, ``^{\mathrm{word,word}}``, with their meaning.
# Upper-case entries are established acronyms.
ABBREVIATIONS: Mapping[str, str] = {
    "act": "activity",
    "add": "addition",
    "ann": "annual",
    "base": "base technology of a retrofit",
    "below": "below the limit",
    "beyond": "beyond the horizon",
    "bud": "budget",
    "cap": "capital (investment)",
    "capex": "capital expenditure",
    "carrier": "carrier",
    "ch": "charge",
    "con": "construction",
    "conv": "conversion",
    "cum": "cumulative",
    "dep": "depreciation",
    "diff": "diffusion",
    "dis": "discharge",
    "disc": "discount",
    "dist": "distance",
    "ex": "existing (per vintage)",
    "existing": "existing (aggregated per year)",
    "exp": "export",
    "fix": "fixed",
    "free": "unbounded",
    "imp": "import",
    "in": "input or inflow",
    "install": "installation",
    "inv": "investment",
    "knowledge": "knowledge (learning)",
    "level": "level",
    "local": "local",
    "loss": "loss",
    "max": "maximum",
    "min": "minimum",
    "model": "modeled",
    "net": "net (balance of all flows)",
    "new": "new investments within the horizon",
    "on": "on (operating)",
    "op": "operation",
    "out": "output",
    "over": "overshoot",
    "pre": "investments before the horizon",
    "prev": "previous year",
    "ref": "reference carrier",
    "retro": "retrofitting",
    "self": "self-discharge",
    "shed": "shed demand",
    "spill": "spillage",
    "spillover": "knowledge spillover",
    "stor": "storage",
    "surv": "surviving (not yet retired)",
    "tech": "technology",
    "tot": "total over the index sets",
    "trans": "transport",
    "unavail": "unavailable (infinite distance)",
    "var": "variable",
    "yr": "yearly",
    "CO_2": "carbon dioxide",
    "E": "energy capacity of storage",
    "EP": "energy-to-power ratio",
    "FLH": "full-load hours",
    "NPC": "net present cost",
}

_SUPERSCRIPT = re.compile(r"\^\{(?P<body>(?:[^{}]|\{[^{}]*\})*)\}")
_MATHRM = re.compile(r"^\\mathrm\{(?P<words>[^{}]*)\}$")
_PLACEHOLDER = re.compile(
    r"\\(?P<kind>sym|idx|set)(?:\[(?P<override>[^\]]*)\])?\{(?P<name>[A-Za-z0-9_]+)\}"
)


# Symbols and placeholders ----------------------------------------------------
#
# These functions only parse strings and need no lookup tables.


def split_subscript(symbol: str) -> tuple[str, str | None]:
    """Split a trailing top-level subscript off a symbol.

    ``F^{\\mathrm{imp}}_{c,n}`` gives ``("F^{\\mathrm{imp}}", "c,n")``.
    """
    depth = 0
    for position in range(len(symbol) - 1, -1, -1):
        char = symbol[position]
        if char == "}":
            depth += 1
        elif char == "{":
            depth -= 1
        elif char == "_" and depth == 0:
            subscript = symbol[position + 1 :]
            if subscript.startswith("{") and subscript.endswith("}"):
                subscript = subscript[1:-1]
            return symbol[:position], subscript
    return symbol, None


def superscript_words(symbol: str) -> list[str]:
    """Return the words of all superscripts of a symbol.

    Raises:
        ValueError: If a superscript is not written as ``^{\\mathrm{...}}``.
    """
    words: list[str] = []
    for match in _SUPERSCRIPT.finditer(symbol):
        mathrm = _MATHRM.match(match["body"])
        if mathrm is None:
            raise ValueError(
                f"superscript {match['body']!r} of {symbol!r} must be written "
                "as \\mathrm{...}"
            )
        words.extend(word.strip() for word in mathrm["words"].split(","))
    return words


def referenced_components(text: str) -> list[str]:
    """Return the names referenced with ``\\sym`` in ``text``, in order."""
    names: list[str] = []
    for match in _PLACEHOLDER.finditer(text):
        if match["kind"] == "sym" and match["name"] not in names:
            names.append(match["name"])
    return names


def _split_entries(text: str) -> list[str]:
    """Split ``h,p,\\tilde{r}`` at top-level commas."""
    entries, depth, current = [], 0, ""
    for char in text:
        if char == "," and depth == 0:
            entries.append(current.strip())
            current = ""
            continue
        depth += {"{": 1, "}": -1}.get(char, 0)
        current += char
    if current.strip():
        entries.append(current.strip())
    return entries


# Notation --------------------------------------------------------------------


class Notation:
    """Render symbols and formulations from a set of model components.

    A notation holds the two lookup tables that every rendering needs: the
    sets by name (index letters and set symbols) and the parameters,
    variables and expressions by name (the targets of ``\\sym``). Build the
    notation of the model with :meth:`for_model` and keep it while rendering;
    tests pass their own tables.

    Example::

        notation = Notation.for_model()
        notation.render_formulation(StorageLevelMaxConstraint)
    """

    def __init__(
        self,
        sets: Mapping[str, Any],
        components: Mapping[str, Any] | None = None,
    ) -> None:
        """Create a notation from explicit lookup tables.

        Args:
            sets: Sets by name; each has ``index_symbol`` and ``set_symbol``.
            components: Parameters, variables and expressions by name; each
                has ``symbol`` and ``indices``. Default: none.
        """
        self.sets: Mapping[str, Any] = sets
        self.components: Mapping[str, Any] = components or {}

    @classmethod
    def for_model(cls, element_classes: Iterable[type] | None = None) -> Notation:
        """Return the notation of the model's sets and components.

        The sets are the structural indices and the domain sets in
        ``own_sets``; the components are those in ``own_parameters``,
        ``variables`` and ``expressions`` of each element class.

        Args:
            element_classes: Element classes to collect from. Default: the
                energy system and all element types.
        """
        from zen_garden.model.component.index import STRUCTURAL_INDICES
        from zen_garden.model.component.set.set import GenericDomainSet

        if element_classes is None:
            from zen_garden.model.element import ELEMENT_TYPE_CLASSES, EnergySystem

            element_classes = (EnergySystem, *ELEMENT_TYPE_CLASSES.values())
        sets: dict[str, Any] = {index.name: index for index in STRUCTURAL_INDICES}
        components: dict[str, Any] = {}
        for element_class in element_classes:
            declared = element_class.__dict__
            for declaration in declared.get("own_sets", ()):
                if issubclass(declaration, GenericDomainSet):
                    sets[declaration.name] = declaration
            for attribute in ("own_parameters", "variables", "expressions"):
                for component in declared.get(attribute, ()):
                    components[component.name] = component
        return cls(sets, components)

    # Sets ----------------------------------------------------------------

    def index_symbol(self, set_name: str) -> str:
        """Return the index letter of a set, e.g. ``n`` for ``set_nodes``."""
        return _lookup(self.sets, set_name, "set").index_symbol

    def set_symbol(self, set_name: str) -> str:
        """Return the symbol of a set, e.g. ``\\mathcal{N}`` for ``set_nodes``."""
        return _lookup(self.sets, set_name, "set").set_symbol

    def subscripts(self, indices: Iterable[str]) -> list[str]:
        """Return the index letters of ``indices``."""
        return [self.index_symbol(index) for index in indices]

    def domain_clause(self, indices: Sequence[str]) -> str:
        """Return ``\\forall n \\in \\mathcal{N},\\ y \\in \\mathcal{Y}``."""
        if not indices:
            return ""
        members = [
            rf"{self.index_symbol(index)} \in {self.set_symbol(index)}"
            for index in indices
        ]
        return r"\forall " + r",\ ".join(members)

    # Components ----------------------------------------------------------

    def full_symbol(self, component: Any, indices: Sequence[str] | None = None) -> str:
        """Return the symbol of a component with its subscripts.

        Args:
            component: A parameter, variable or expression with ``symbol``.
            indices: Explicit subscripts (e.g. ``["h", "p", "y-1"]``); one per
                declared index. Default: the index letters of its indices.

        Raises:
            ValueError: If ``indices`` does not have one entry per index.
        """
        if indices is None:
            indices = self.subscripts(component.indices)
        elif len(indices) != len(component.indices):
            raise ValueError(
                f"{component.name!r} has {len(component.indices)} indices "
                f"{component.indices!r}, but {len(indices)} subscripts were given: "
                f"{list(indices)!r}"
            )
        if not indices:
            return component.symbol
        return f"{component.symbol}_{{{','.join(indices)}}}"

    def resolve(
        self, text: str, on_reference: Callable[[str], None] | None = None
    ) -> str:
        """Replace the ``\\sym``, ``\\idx`` and ``\\set`` placeholders in ``text``.

        Args:
            text: LaTeX with placeholders.
            on_reference: Called with the name of every referenced component.

        Raises:
            KeyError: For an unknown component or set name.
            ValueError: For a wrong number of explicit subscripts.
        """

        def replace(match: re.Match[str]) -> str:
            kind, name, override = match["kind"], match["name"], match["override"]
            if kind == "idx":
                return self.index_symbol(name)
            if kind == "set":
                return self.set_symbol(name)
            component = _lookup(self.components, name, "component")
            if on_reference is not None:
                on_reference(name)
            if override is None:
                return self.full_symbol(component)
            if not override.strip():
                return component.symbol
            return self.full_symbol(component, _split_entries(override))

        return _PLACEHOLDER.sub(replace, text)

    def render_formulation(self, component: Any) -> str:
        """Return the complete LaTeX formulation of a constraint or expression.

        Constraints render as ``<formulation> \\quad <domain clause>``,
        expressions as ``<symbol> := <formulation> \\quad <domain clause>``.
        The author writes only the mathematical core in
        ``component.formulation``.
        """
        body = self.resolve(component.formulation)
        if getattr(component, "symbol", None) and not _is_constraint(component):
            body = f"{self.full_symbol(component)} := {body}"
        clause = self.domain_clause(component.indices)
        return f"{body} \\quad {clause}" if clause else body


def _lookup(table: Mapping[str, Any], name: str, kind: str) -> Any:
    try:
        return table[name]
    except KeyError as error:
        raise KeyError(f"Unknown {kind} {name!r} in notation") from error


def _is_constraint(component: Any) -> bool:
    from zen_garden.model.component.constraint.constraint import GenericConstraint

    return isinstance(component, type) and issubclass(component, GenericConstraint)
