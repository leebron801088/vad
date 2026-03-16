"""Simple registries used across the project."""

from __future__ import annotations

from typing import Any, Callable


class Registry:
    """A lightweight name-to-callable registry."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._items: dict[str, Callable[..., Any]] = {}

    def register(self, key: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Register a callable under the provided key."""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            if key in self._items:
                raise KeyError(f"{key} is already registered in {self.name}")
            self._items[key] = fn
            return fn

        return decorator

    def get(self, key: str) -> Callable[..., Any]:
        """Return a registered callable."""

        if key not in self._items:
            raise KeyError(f"{key} is not registered in {self.name}")
        return self._items[key]

    def build(self, key: str, *args: Any, **kwargs: Any) -> Any:
        """Construct an item from the registry."""

        return self.get(key)(*args, **kwargs)
