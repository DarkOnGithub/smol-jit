"""Lazy public surface for the Triton backend.

Importing this package only imports the fixed scheduling policy.  Triton and
PyTorch CUDA availability are checked by :class:`TritonBackend` or
:class:`TritonCompiler` construction.
"""

from __future__ import annotations

from importlib import import_module

from .schedule import TritonSchedulePolicy

_LAZY = {
    "TARGET_COMPUTE_CAPABILITY": (".compiler", "TARGET_COMPUTE_CAPABILITY"),
    "TritonBackend": (".backend", "TritonBackend"),
    "TritonCapabilities": (".backend", "TritonCapabilities"),
    "TritonOptions": (".compiler", "TritonOptions"),
    "TritonCompiler": (".compiler", "TritonCompiler"),
    "TritonKernelResource": (".compiler", "TritonKernelResource"),
    "TritonBufferMetadata": (".compiler", "TritonBufferMetadata"),
    "TritonConfigSpec": (".compiler", "TritonConfigSpec"),
    "TRITON_CONFIG_CHOICES": (".compiler", "TRITON_CONFIG_CHOICES"),
    "TRITON_MAX_VERSION": (".compiler", "TRITON_MAX_VERSION"),
    "TritonRuntimeIdentity": (".compiler", "TritonRuntimeIdentity"),
    "TritonIdentity": (".compiler", "TritonIdentity"),
    "compile_triton_kernel": (".compiler", "compile_triton_kernel"),
    "select_triton_config": (".compiler", "select_triton_config"),
    "validate_triton_availability": (".compiler", "validate_triton_availability"),
    "render_triton_kernel": (".compiler", "render_triton_kernel"),
    "ReplayUnavailable": (".backend", "ReplayUnavailable"),
    "TritonReplayResource": (".replay", "TritonReplayResource"),
    "TritonReplayBindingError": (".replay", "TritonReplayBindingError"),
    "TritonReplayError": (".replay", "TritonReplayError"),
    "TritonReplayBuildError": (".replay", "TritonReplayBuildError"),
    "TritonReplayCleanupError": (".replay", "TritonReplayCleanupError"),
    "TritonReplayUnavailable": (".replay", "TritonReplayUnavailable"),
    "CUDA_DEVICE": (".runtime", "CUDA_DEVICE"),
    "GPU_DEVICE": (".runtime", "GPU_DEVICE"),
    "CUDA_DEVICE_NAME": (".runtime", "CUDA_DEVICE_NAME"),
    "CUDA_COMPUTE_CAPABILITY": (".runtime", "CUDA_COMPUTE_CAPABILITY"),
    "TorchCudaExecutionRuntime": (".runtime", "TorchCudaExecutionRuntime"),
    "TorchCudaArena": (".runtime", "TorchCudaArena"),
    "TorchCudaBuffer": (".runtime", "TorchCudaBuffer"),
    "TritonRuntimeError": (".runtime", "TritonRuntimeError"),
    "TritonRuntimeUnavailable": (".runtime", "TritonRuntimeUnavailable"),
    "torch_buffer_metadata": (".runtime", "torch_buffer_metadata"),
    "torch_dtype_to_engine": (".runtime", "torch_dtype_to_engine"),
}
_LAZY.update({
    name: (".compiler", name)
    for name in (
        "TRITON_ABI_VERSION", "TARGET_DEVICE", "TARGET_NAME", "TritonBackendError", "TritonCapabilityError",
        "TritonDependencyError", "TritonMissingDependencyError", "TritonCUDAError",
        "TritonDeviceError", "TritonVersionError", "TritonVersionCapabilityError",
        "TritonAPIError", "TritonCompilationError", "TritonCompilerError",
        "TritonResourceError", "TritonAvailabilityError", "TritonResourceValidationError",
    )
})


def __getattr__(name: str) -> object:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(name)
    module_name, attribute = target
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


__all__ = [
    "CUDA_COMPUTE_CAPABILITY",
    "CUDA_DEVICE",
    "CUDA_DEVICE_NAME",
    "GPU_DEVICE",
    "TARGET_COMPUTE_CAPABILITY",
    "TARGET_DEVICE",
    "TARGET_NAME",
    "TRITON_ABI_VERSION",
    "TRITON_CONFIG_CHOICES",
    "TRITON_MAX_VERSION",
    "ReplayUnavailable",
    "TorchCudaArena",
    "TorchCudaBuffer",
    "TorchCudaExecutionRuntime",
    "TritonAPIError",
    "TritonAvailabilityError",
    "TritonBackend",
    "TritonBackendError",
    "TritonBufferMetadata",
    "TritonCUDAError",
    "TritonCapabilities",
    "TritonCapabilityError",
    "TritonCompilationError",
    "TritonCompiler",
    "TritonCompilerError",
    "TritonConfigSpec",
    "TritonDependencyError",
    "TritonDeviceError",
    "TritonIdentity",
    "TritonKernelResource",
    "TritonMissingDependencyError",
    "TritonOptions",
    "TritonReplayBindingError",
    "TritonReplayBuildError",
    "TritonReplayCleanupError",
    "TritonReplayError",
    "TritonReplayResource",
    "TritonReplayUnavailable",
    "TritonResourceError",
    "TritonResourceValidationError",
    "TritonRuntimeError",
    "TritonRuntimeIdentity",
    "TritonRuntimeUnavailable",
    "TritonSchedulePolicy",
    "TritonVersionCapabilityError",
    "TritonVersionError",
    "compile_triton_kernel",
    "render_triton_kernel",
    "select_triton_config",
    "torch_buffer_metadata",
    "torch_dtype_to_engine",
    "validate_triton_availability",
]
