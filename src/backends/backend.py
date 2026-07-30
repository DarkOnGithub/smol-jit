from abc import ABC
from dataclasses import dataclass, field
from typing import Literal, TypeAlias


DeviceLike: TypeAlias = Literal["cpu", "gpu"]


@dataclass(frozen=True, slots=True)
class FusionCapabilities:
    """Features a backend permits inside one fused range region.

    These flags describe future backend lowering capability.  They do not
    promise that the structural RangeKernel IR can execute on this backend.
    """

    dynamic_indexing: bool = True
    predicated_loads: bool = True
    compound_reductions: bool = True

    def __post_init__(self) -> None:
        for name in ("dynamic_indexing", "predicated_loads", "compound_reductions"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"fusion capability {name} must be a bool")


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    """Immutable backend capability aggregate."""

    fusion: FusionCapabilities = field(default_factory=FusionCapabilities)

    def __post_init__(self) -> None:
        if not isinstance(self.fusion, FusionCapabilities):
            raise TypeError("backend capabilities fusion must be FusionCapabilities")


class Backend(ABC):
    _name: str
    _device: DeviceLike

    def __init__(
        self,
        name: str,
        device: DeviceLike,
        capabilities: BackendCapabilities | None = None,
    ) -> None:
        if capabilities is not None and not isinstance(
            capabilities, BackendCapabilities
        ):
            raise TypeError("capabilities must be BackendCapabilities or None")
        self._name = name
        self._device = device
        self._capabilities = (
            BackendCapabilities() if capabilities is None else capabilities
        )

    @property
    def backend_name(self) -> str:
        return self._name

    @property
    def device(self) -> DeviceLike:
        return self._device

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._capabilities
