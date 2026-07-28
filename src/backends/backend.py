from abc import ABC
from typing import Literal, TypeAlias


DeviceLike: TypeAlias = Literal["cpu", "gpu"]


class Backend(ABC):
    _name: str
    _device: DeviceLike

    def __init__(self, name: str, device: DeviceLike) -> None:
        self._name = name
        self._device = device

    @property
    def backend_name(self) -> str:
        return self._name

    @property
    def device(self) -> DeviceLike:
        return self._device
