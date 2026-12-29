"""Event utilities for the plugin system.

Provides a base `Event` enum and an `EventPublisher` to register and trigger
events.
"""

from collections.abc import Iterable
from enum import Enum, auto
from typing import Callable


class Event(Enum):
    """Base enum for plugin events.

    Extend this class to declare specific events used by plugins.

    Example:

        >>> class Event(Enum):
        >>>     after_model_construction = auto()

        The event definition can be used as a decorator as:

        >>> @EventPublisher.register(Event.after_model_construction)
        >>> def any_function(any_arg):
        >>>     pass

        The event can be triggered in the core as:

        >>> EventPublisher.trigger(Event.after_model_schema_creation, any_arg)

    """

    #: Fired once the :class:`~zen_garden.model.schema.ModelSchema` has been
    #: created and plugins have been registered, before any scenario is run.
    #: Observers receive the ``ModelSchema`` instance and may extend it with
    #: ``add_set``, ``add_parameter``, ``add_variable``, ``add_expression`` and
    #: ``add_constraint``.
    after_model_schema_creation = auto()

    #: Placeholder events used only by the test suite and the plugin template.
    test_event1 = auto()
    test_event2 = auto()


class EventPublisher:
    """Class to register and trigger events.

    Observers are callables that can be registered to a specific event.
    When an event is triggered, all registered observers are
    invoked in registration order with the provided arguments.

    A plugin module is imported only once per process, so its observers stay
    registered. If a later run does not use the plugin, its observers are
    skipped (see :meth:`activate_plugins`).

    Example:
        An observer is defined in a plugin module as a function decorated
        with `EventPublisher.register`:

        >>> @EventPublisher.register(Event.after_model_construction)
        >>> def any_function(any_arg):
        >>>     pass

    Todo:
        - call deregistration in core
    """

    __observers: dict[Event, list[Callable]] = {}
    # Packages of all plugins loaded so far, and of those used by the current run.
    __plugin_packages: set[str] = set()
    __active_packages: set[str] = set()

    @classmethod
    def observers(cls):
        """Returns all observers registered."""
        return {k: list(v) for k, v in cls.__observers.items()}

    @classmethod
    def register(cls, event: Event):
        """Decorator that registers a callable as an observer for `event`.

        Args:
            event (Event): The event value to register the observer for.

        Returns:
            Callable: A decorator which takes a function and registers it.
        """

        def decorator(observer, **kwargs):
            if event not in cls.__observers:
                cls.__observers[event] = []
            cls.__observers[event].append(observer)
            return observer

        return decorator

    @classmethod
    def deregister_all(cls):
        """Deregister all observers for all events."""
        cls.__observers = {}
        cls.__plugin_packages = set()
        cls.__active_packages = set()

    @classmethod
    def activate_plugins(cls, packages: Iterable[str]) -> None:
        """Set the plugins of the current run.

        Observers defined in any other plugin that was loaded earlier are not
        called until it is activated again. Observers that are not defined in a
        plugin are always called.

        Args:
            packages: Names of the packages (or modules) that contain the plugins.
        """
        cls.__active_packages = set(packages)
        cls.__plugin_packages |= cls.__active_packages

    @classmethod
    def __is_active(cls, observer: Callable) -> bool:
        """Return whether an observer is called in the current run."""
        module = getattr(observer, "__module__", None) or ""

        def is_in(packages: set[str]) -> bool:
            return any(
                module == package or module.startswith(f"{package}.")
                for package in packages
            )

        return is_in(cls.__active_packages) or not is_in(cls.__plugin_packages)

    @classmethod
    def trigger(cls, event: Event, *args, **kwargs):
        """Trigger `event` and call all registered observers of the current run.

        Args:
            event (Event): The event to trigger.
            *args: Positional arguments passed to observer callables.
            **kwargs: Keyword arguments passed to observer callables.

        Todo:
            - Add logging
        """
        for observer in cls.__observers.get(event, []):
            if cls.__is_active(observer):
                observer(*args, **kwargs)
