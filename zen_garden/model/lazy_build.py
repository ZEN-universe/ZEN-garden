"""Build model components on first use, independent of declaration order.

The construction service declares every parameter, mask and expression with
the function that builds it. A component is built when the service reaches it
or earlier, when another component reads it through the model view
(``m.param``, ``m.mask``, ``m.expr``). Components therefore do not list what
they read, and the order of the component lists does not matter.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

Key = tuple[str, str]


class LazyBuilder:
    """Track declared components and build each one once, on demand."""

    def __init__(self) -> None:
        self._pending: dict[Key, Callable[[], Any]] = {}
        self._built: set[Key] = set()
        self._building: list[Key] = []

    def reset(self) -> None:
        """Forget all declared and built components (new model construction)."""
        self._pending.clear()
        self._built.clear()
        self._building.clear()

    def declare(self, kind: str, name: str, build: Callable[[], Any]) -> None:
        """Declare a component that ``build()`` builds and registers.

        Raises:
            ValueError: If a different component of the same kind and name is
                already declared.
        """
        key = (kind, name)
        if key in self._pending or key in self._built:
            raise ValueError(f"Multiple {kind} specifications define {name!r}")
        self._pending[key] = build

    def require(
        self, kind: str, name: str, build: Callable[[], Any] | None = None
    ) -> None:
        """Build a component now unless it is built already.

        Args:
            kind: Component kind, e.g. ``"expression"``.
            name: Component name.
            build: Builds the component if it was not declared (for example a
                mask that only other masks read). Without it, an undeclared
                component is left to the registry lookup, which reports it.

        Raises:
            ValueError: If the component is required while it is being built,
                naming the cycle.
        """
        key = (kind, name)
        if key in self._built:
            return
        if key in self._building:
            cycle = " -> ".join(
                n for _, n in self._building[self._building.index(key) :]
            )
            raise ValueError(f"Cyclic {kind} reads: {cycle} -> {name}")
        build = self._pending.get(key, build)
        if build is None:
            return
        self._building.append(key)
        try:
            build()
        finally:
            self._building.pop()
        self._pending.pop(key, None)
        self._built.add(key)

    def require_all(self, kind: str) -> None:
        """Build every declared component of ``kind`` not built yet, in order."""
        for pending_kind, name in list(self._pending):
            if pending_kind == kind:
                self.require(kind, name)
