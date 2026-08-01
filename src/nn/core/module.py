"""Small, eager Python-side module tree for the lazy tensor core.

Modules do not own mutable tensor storage.  A parameter is a registered
``core.Tensor`` handle, and loading a state dict replaces that handle.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Self

from core import Tensor


@dataclass(frozen=True, slots=True)
class LoadStateDictResult:
    """The names which could not be matched while loading a state dict."""

    missing_keys: list[str]
    unexpected_keys: list[str]


class Module:
    """Base class for composable neural-network modules.

    Assigning a :class:`Tensor` or another :class:`Module` registers it.  A
    later assignment of an ordinary object (or deletion) removes any old
    registration for that attribute.
    """

    _parameters: OrderedDict[str, Tensor | None]
    _modules: OrderedDict[str, Module | None]
    _training: bool

    def __init__(self) -> None:
        object.__setattr__(self, "_parameters", OrderedDict())
        object.__setattr__(self, "_modules", OrderedDict())
        object.__setattr__(self, "_training", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {"_parameters", "_modules", "_training"}:
            object.__setattr__(self, name, value)
            return

        parameters = self.__dict__.get("_parameters")
        modules = self.__dict__.get("_modules")
        if isinstance(value, Tensor):
            if parameters is None or modules is None:
                raise RuntimeError("Module must be initialized before registering values")
            modules.pop(name, None)
            parameters[name] = value
        elif isinstance(value, Module):
            if parameters is None or modules is None:
                raise RuntimeError("Module must be initialized before registering values")
            parameters.pop(name, None)
            modules[name] = value
        elif value is None and parameters is not None and modules is not None:
            # ``register_parameter(name, None)`` can still create an explicit
            # empty slot; ordinary attribute assignment removes registration.
            parameters.pop(name, None)
            modules.pop(name, None)
        elif parameters is not None and modules is not None:
            parameters.pop(name, None)
            modules.pop(name, None)
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        parameters = self.__dict__.get("_parameters")
        modules = self.__dict__.get("_modules")
        if parameters is not None:
            parameters.pop(name, None)
        if modules is not None:
            modules.pop(name, None)
        object.__delattr__(self, name)

    def register_parameter(self, name: str, parameter: Tensor | None) -> None:
        """Register one tensor parameter under ``name``."""
        self._check_name(name)
        if parameter is not None and not isinstance(parameter, Tensor):
            raise TypeError("parameter must be a Tensor or None")
        self._modules.pop(name, None)
        self._parameters[name] = parameter
        object.__setattr__(self, name, parameter)

    def add_module(self, name: str, module: Module | None) -> None:
        """Register one child module under ``name``."""
        self._check_name(name)
        if module is not None and not isinstance(module, Module):
            raise TypeError("module must be a Module or None")
        self._parameters.pop(name, None)
        self._modules[name] = module
        object.__setattr__(self, name, module)

    @staticmethod
    def _check_name(name: str) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("registered names must be non-empty strings")
        if "." in name:
            raise ValueError("registered names may not contain '.'")

    def named_parameters(
        self, prefix: str = "", *, remove_duplicate: bool = True
    ) -> Iterator[tuple[str, Tensor]]:
        """Yield ``(qualified_name, parameter)`` pairs in registration order."""
        seen: set[int] = set()

        def visit(module: Module, current_prefix: str) -> Iterator[tuple[str, Tensor]]:
            for name, parameter in module._parameters.items():
                if parameter is None:
                    continue
                if remove_duplicate and id(parameter) in seen:
                    continue
                seen.add(id(parameter))
                yield (f"{current_prefix}.{name}" if current_prefix else name, parameter)
            for name, child in module._modules.items():
                if child is not None:
                    child_prefix = f"{current_prefix}.{name}" if current_prefix else name
                    yield from visit(child, child_prefix)

        yield from visit(self, prefix)

    def parameters(self, *, remove_duplicate: bool = True) -> Iterator[Tensor]:
        """Yield registered parameters recursively."""
        for _, parameter in self.named_parameters(remove_duplicate=remove_duplicate):
            yield parameter

    def named_modules(
        self, prefix: str = "", *, remove_duplicate: bool = True
    ) -> Iterator[tuple[str, Module]]:
        """Yield this module and its children as qualified name pairs."""
        seen: set[int] = set()

        def visit(module: Module, current_prefix: str) -> Iterator[tuple[str, Module]]:
            if remove_duplicate and id(module) in seen:
                return
            seen.add(id(module))
            yield current_prefix, module
            for name, child in module._modules.items():
                if child is not None:
                    child_prefix = f"{current_prefix}.{name}" if current_prefix else name
                    yield from visit(child, child_prefix)

        yield from visit(self, prefix)

    def modules(self, *, remove_duplicate: bool = True) -> Iterator[Module]:
        """Yield this module and its children recursively."""
        for _, module in self.named_modules(remove_duplicate=remove_duplicate):
            yield module

    def get_module(self, path: str) -> Module:
        """Resolve a dotted child-module path; ``""`` returns ``self``."""
        if path == "":
            return self
        current: Module = self
        for name in path.split("."):
            if name not in current._modules or current._modules[name] is None:
                raise KeyError(f"module path not found: {path!r}")
            current = current._modules[name]  # type: ignore[assignment]
        return current

    def train(self, mode: bool = True) -> Self:
        """Set training mode recursively and return ``self``."""
        if not isinstance(mode, bool):
            raise TypeError("mode must be a bool")
        self._training = mode
        for child in self._modules.values():
            if child is not None:
                child.train(mode)
        return self

    def eval(self) -> Self:
        """Set evaluation mode recursively and return ``self``."""
        return self.train(False)

    @property
    def training(self) -> bool:
        return self._training

    def state_dict(self) -> OrderedDict[str, Tensor]:
        """Return all registered parameters, including tied-name aliases."""
        state: OrderedDict[str, Tensor] = OrderedDict()

        def visit(module: Module, prefix: str) -> None:
            for name, parameter in module._parameters.items():
                if parameter is not None:
                    state[f"{prefix}.{name}" if prefix else name] = parameter
            for name, child in module._modules.items():
                if child is not None:
                    visit(child, f"{prefix}.{name}" if prefix else name)

        visit(self, "")
        return state

    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True
    ) -> LoadStateDictResult:
        """Replace registered tensor handles from ``state_dict``.

        Array-like values are converted to tensors with the destination
        parameter's dtype and device.  A single replacement is reused for all
        names which originally pointed at the same tensor, preserving tied
        parameter identity.
        """
        expected = self.state_dict()
        missing = [name for name in expected if name not in state_dict]
        unexpected = [name for name in state_dict if name not in expected]
        result = LoadStateDictResult(missing, unexpected)
        if strict and (missing or unexpected):
            details: list[str] = []
            if missing:
                details.append(f"Missing key(s): {', '.join(missing)}")
            if unexpected:
                details.append(f"Unexpected key(s): {', '.join(unexpected)}")
            raise RuntimeError("Error(s) in loading state_dict: " + "; ".join(details))

        replacements: dict[int, Tensor] = {}
        for name, old_parameter in expected.items():
            if name not in state_dict:
                continue
            old_id = id(old_parameter)
            replacement = replacements.get(old_id)
            if replacement is None:
                value = state_dict[name]
                replacement = (
                    value
                    if isinstance(value, Tensor)
                    else Tensor.tensor(
                        value, dtype=old_parameter.dtype, device=old_parameter.device
                    )
                )
                if replacement.shape != old_parameter.shape:
                    raise ValueError(
                        f"shape mismatch for {name!r}: expected {old_parameter.shape}, "
                        f"got {replacement.shape}"
                    )
                if replacement.device != old_parameter.device:
                    raise ValueError(
                        f"device mismatch for {name!r}: expected {old_parameter.device!r}, "
                        f"got {replacement.device!r}"
                    )
                if replacement.dtype != old_parameter.dtype:
                    replacement = replacement.cast(old_parameter.dtype)
                replacements[old_id] = replacement
        # Apply by original identity, rather than only by supplied name.  In
        # particular, a partial non-strict load must not silently break a tied
        # parameter just because one of its aliases was omitted.
        for name, old_parameter in expected.items():
            replacement = replacements.get(id(old_parameter))
            if replacement is not None:
                owner, leaf = self._owner_for_parameter(name)
                setattr(owner, leaf, replacement)
        return result

    def _owner_for_parameter(self, path: str) -> tuple[Module, str]:
        pieces = path.split(".")
        owner = self.get_module(".".join(pieces[:-1]))
        return owner, pieces[-1]

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(f"{type(self).__name__}.forward() is not implemented")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)


class ModuleList(Module):
    """A list-like container whose children have numeric registration names."""

    def __init__(self, modules: Iterator[Module] | list[Module] | tuple[Module, ...] = ()) -> None:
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
        if not isinstance(module, Module):
            raise TypeError("ModuleList entries must be Modules")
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

    def extend(self, modules: Iterator[Module] | list[Module] | tuple[Module, ...]) -> Self:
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
