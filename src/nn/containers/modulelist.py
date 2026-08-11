"""List-like module container."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from ..core.module import Module


class ModuleList(Module):
    """A list-like container whose children have numeric registration names."""

    def __init__(self, modules: Iterable[Module] = ()) -> None:
        super().__init__()
        for index, module in enumerate(modules):
            if not isinstance(module, Module):
                raise TypeError("ModuleList entries must be Modules")
            self.add_module(str(index), module)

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
