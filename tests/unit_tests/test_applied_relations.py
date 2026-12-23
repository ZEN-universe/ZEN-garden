"""Snapshot of the relations applied to every parameter, variable and constraint.

A new relation set with ``apply_by_default=True`` makes every component on its
dimensions sparser, without touching those components. This test makes such a
change visible in review: the applied relations are derived from the
declarations alone (no input data) and compared with
``snapshots/applied_relations.json``.

After an intended change, update the snapshot with::

    $env:ZEN_UPDATE_SNAPSHOTS = "1"; pytest tests/unit_tests/test_applied_relations.py
"""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock

from tests.unit_tests.test_component_contracts import _all_components
from zen_garden.model.component.building_blocks import HasIndexRelations, HasIndices
from zen_garden.model.component.set.set import GenericDomainSet, GenericRelationSet
from zen_garden.model.registries.set import DomainSet, RelationSet
from zen_garden.model.registries.set_registry import SetRegistry

SNAPSHOT = Path(__file__).parent / "snapshots" / "applied_relations.json"


def _declared_registry(components) -> SetRegistry:
    """Return a set registry with every declared set and relation, without data."""
    registry = SetRegistry(MagicMock())
    for component in components:
        if issubclass(component, GenericDomainSet):
            registry.add_domain(DomainSet(component.name, []))
            if component.subset_of is not None:
                registry.subset_parents[component.name] = component.subset_of.name
    for component in components:
        if issubclass(component, GenericRelationSet):
            registry.add_relation(
                RelationSet(
                    component.name,
                    tuple(dimension.name for dimension in component.dimensions),
                    [],
                    component.doc,
                    component.apply_by_default,
                )
            )
    return registry


def applied_relations() -> dict[str, list[str]]:
    """Return ``{"<kind>:<name>": [relation names]}`` for all indexed components."""
    components = _all_components()
    registry = _declared_registry(components)
    applied = {}
    for component in components:
        if not (
            issubclass(component, HasIndexRelations)
            and issubclass(component, HasIndices)
        ):
            continue
        selected = registry._select_relations(
            tuple(component.indices),
            component.index_relations,
            component.exclude_relations,
            component.apply_default_relations,
        )
        kind = next(
            c.__name__ for c in component.__mro__ if c.__name__.startswith("Generic")
        )
        applied[f"{kind}:{component.name}"] = sorted(name for name, _ in selected)
    return dict(sorted(applied.items()))


def test_applied_relations_match_the_snapshot():
    current = applied_relations()
    if os.environ.get("ZEN_UPDATE_SNAPSHOTS") or not SNAPSHOT.exists():
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(
            json.dumps(current, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    changed = {
        name: (expected.get(name), current.get(name))
        for name in sorted(set(expected) | set(current))
        if expected.get(name) != current.get(name)
    }
    assert not changed, (
        "Applied relations changed (snapshot -> now). If intended, update the "
        f"snapshot with ZEN_UPDATE_SNAPSHOTS=1: {changed}"
    )
