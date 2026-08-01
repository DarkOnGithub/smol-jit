"""List-like module container."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Self

from ..core.module import Module


class ModuleList(Module):
    """A list-like container whose children have numeric registration names."""

    def __init__(self, modules: Iterable[Module] = ()) -> None:
        super().__init__()
        self.extend(modules)

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self) -> Iterator[Module]:
        for module in self._modules.values():
            if module is not None:
                yield module

    def __getitem__(self, index: int | slice) -> Module | list[Module]:
        values = list(self)
        if isinstance(index, slice):
            return values[index]
        return values[index]

    def __setitem__(self, index: int, module: Module) -> None:
        self._validate_module(module)
        index = self._normalize_index(index)
        self._modules[str(index)] = module
        object.__setattr__(self, str(index), module)

    def __delitem__(self, index: int) -> None:
        index = self._normalize_index(index)
        values = list(self)
        del values[index]
        self._set_values(values)

    def append(self, module: Module) -> Self:
        self._validate_module(module)
        self.add_module(str(len(self)), module)
        return self

    def extend(self, modules: Iterable[Module]) -> Self:
        for module in modules:
            self.append(module)
        return self

    def insert(self, index: int, module: Module) -> None:
        self._validate_module(module)
        values = list(self)
        values.insert(max(0, min(index, len(values))), module)
        self._set_values(values)

    def _set_values(self, values: list[Module]) -> None:
        for name in tuple(self._modules):
            object.__delattr__(self, name)
        self._modules.clear()
        for index, module in enumerate(values):
            self.add_module(str(index), module)

    @staticmethod
    def _validate_module(module: Module) -> None:
        if not isinstance(module, Module):
            raise TypeError("ModuleList entries must be Modules")

    def _normalize_index(self, index: int) -> int:
        if not isinstance(index, int):
            raise TypeError("ModuleList indices must be integers or slices")
        normalized = index + len(self) if index < 0 else index
        if normalized < 0 or normalized >= len(self):
            raise IndexError("ModuleList index out of range")
        return normalized
