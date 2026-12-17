"""Mathematical notation of the model components.

Every symbol is declared exactly once, on its component:

* a domain set or structural index declares ``index_symbol`` (``n``) and
  ``set_symbol`` (``\\mathcal{N}``);
* a parameter, variable or expression declares its base ``symbol`` without
  subscripts (``F^{\\mathrm{imp}}``).

Subscripts and "for all" clauses are generated from ``indices``, so they can
no longer drift from the code. Formulations reference components by name
with three placeholders, resolved by :func:`resolve`:

=================================  ===========================================
``\\sym{capacity}``                 ``K_{h,p,y}``: symbol with its indices
``\\sym[h,p,y-1]{capacity}``        ``K_{h,p,y-1}``: explicit subscripts
``\\sym[]{capacity}``               ``K``: base symbol only
``\\idx{set_nodes}``                ``n``: index letter of a set
``\\set{set_storage_technologies}`` ``\\mathcal{H}^{\\mathrm{stor}}``
=================================  ===========================================
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import cache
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


# Lookup ----------------------------------------------------------------------


@cache
def model_sets() -> dict[str, type]:
    """Return the domain sets of all element types and the structural indices."""
    from zen_garden.model.component.index import STRUCTURAL_INDICES
    from zen_garden.model.component.set.set import GenericDomainSet
    from zen_garden.model.element import ELEMENT_TYPE_CLASSES, EnergySystem

    found: dict[str, type] = {index.name: index for index in STRUCTURAL_INDICES}
    for element_class in (EnergySystem, *ELEMENT_TYPE_CLASSES.values()):
        for declaration in element_class.__dict__.get("own_sets", ()):
            if issubclass(declaration, GenericDomainSet):
                found[declaration.name] = declaration
    return found


@cache
def model_components() -> dict[str, type]:
    """Return the parameters, variables and expressions of all element types."""
    from zen_garden.model.element import ELEMENT_TYPE_CLASSES, EnergySystem

    found: dict[str, type] = {}
    for element_class in (EnergySystem, *ELEMENT_TYPE_CLASSES.values()):
        for attribute in ("own_parameters", "variables", "expressions"):
            for component in element_class.__dict__.get(attribute, ()):
                found[component.name] = component
    return found


def _lookup(table: Mapping[str, type], name: str, kind: str) -> type:
    try:
        return table[name]
    except KeyError as error:
        raise KeyError(f"Unknown {kind} {name!r} in notation") from error


def index_symbol(set_name: str, sets: Mapping[str, type] | None = None) -> str:
    """Return the index letter of a set, e.g. ``n`` for ``set_nodes``."""
    return _lookup(sets or model_sets(), set_name, "set").index_symbol


def set_symbol(set_name: str, sets: Mapping[str, type] | None = None) -> str:
    """Return the symbol of a set, e.g. ``\\mathcal{N}`` for ``set_nodes``."""
    return _lookup(sets or model_sets(), set_name, "set").set_symbol


# Symbols ---------------------------------------------------------------------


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


def subscripts(
    indices: Iterable[str], sets: Mapping[str, type] | None = None
) -> list[str]:
    """Return the index letters of ``indices``."""
    return [index_symbol(index, sets) for index in indices]


def full_symbol(
    component: Any,
    indices: Sequence[str] | None = None,
    sets: Mapping[str, type] | None = None,
) -> str:
    """Return the symbol of a component with its subscripts.

    Args:
        component: A parameter, variable or expression with ``symbol``.
        indices: Explicit subscripts (e.g. ``["h", "p", "y-1"]``); one per
            declared index. Default: the index letters of its indices.
        sets: Set lookup by name; default: the sets of the model.

    Raises:
        ValueError: If ``indices`` does not have one entry per index.
    """
    if indices is None:
        indices = subscripts(component.indices, sets)
    elif len(indices) != len(component.indices):
        raise ValueError(
            f"{component.name!r} has {len(component.indices)} indices "
            f"{component.indices!r}, but {len(indices)} subscripts were given: "
            f"{list(indices)!r}"
        )
    if not indices:
        return component.symbol
    return f"{component.symbol}_{{{','.join(indices)}}}"


def domain_clause(
    indices: Sequence[str], sets: Mapping[str, type] | None = None
) -> str:
    """Return ``\\forall n \\in \\mathcal{N},\\ y \\in \\mathcal{Y}`` for indices."""
    if not indices:
        return ""
    lookup = sets or model_sets()
    members = [
        rf"{index_symbol(index, lookup)} \in {set_symbol(index, lookup)}"
        for index in indices
    ]
    return r"\forall " + r",\ ".join(members)


# Formulations ----------------------------------------------------------------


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


def resolve(
    text: str,
    components: Mapping[str, type] | None = None,
    sets: Mapping[str, type] | None = None,
    on_reference: Callable[[str], None] | None = None,
) -> str:
    """Replace the ``\\sym``, ``\\idx`` and ``\\set`` placeholders in ``text``.

    Args:
        text: LaTeX with placeholders.
        components: Component lookup by name; default: the model components.
        sets: Set lookup by name; default: the sets of the model.
        on_reference: Called with the name of every referenced component.

    Raises:
        KeyError: For an unknown component or set name.
        ValueError: For a wrong number of explicit subscripts.
    """
    component_table = components if components is not None else model_components()

    def replace(match: re.Match[str]) -> str:
        kind, name, override = match["kind"], match["name"], match["override"]
        if kind == "idx":
            return index_symbol(name, sets)
        if kind == "set":
            return set_symbol(name, sets)
        component = _lookup(component_table, name, "component")
        if on_reference is not None:
            on_reference(name)
        if override is None:
            return full_symbol(component, sets=sets)
        if not override.strip():
            return component.symbol
        return full_symbol(component, _split_entries(override), sets)

    return _PLACEHOLDER.sub(replace, text)


def referenced_components(text: str) -> list[str]:
    """Return the names referenced with ``\\sym`` in ``text``, in order."""
    names: list[str] = []
    for match in _PLACEHOLDER.finditer(text):
        if match["kind"] == "sym" and match["name"] not in names:
            names.append(match["name"])
    return names


def render_formulation(
    component: Any,
    components: Mapping[str, type] | None = None,
    sets: Mapping[str, type] | None = None,
) -> str:
    """Return the complete LaTeX formulation of a constraint or expression.

    Constraints render as ``<formulation> \\quad <domain clause>``,
    expressions as ``<symbol> := <formulation> \\quad <domain clause>``. The
    author writes only the mathematical core in ``component.formulation``.
    """
    body = resolve(component.formulation, components, sets)
    if getattr(component, "symbol", None) and not _is_constraint(component):
        body = f"{full_symbol(component, sets=sets)} := {body}"
    clause = domain_clause(component.indices, sets)
    return f"{body} \\quad {clause}" if clause else body


def _is_constraint(component: Any) -> bool:
    from zen_garden.model.component.constraint.constraint import GenericConstraint

    return isinstance(component, type) and issubclass(component, GenericConstraint)
