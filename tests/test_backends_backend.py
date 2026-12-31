from __future__ import annotations

import ctypes
import sys

import numpy as np
import pytest

from backends import Backend
from backends._shared import json_identity
from backends.c import (
    CBackend,
    CBufferMetadata,
    CKernelResource,
    COptions,
    CResourceError,
    compiler,
)
from execution import CompiledProgramManifest


def _resource() -> CKernelResource:
    function_type = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p))
    function = function_type(lambda _buffers: 0)
    function.restype = ctypes.c_int32
    function.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    return CKernelResource(
        symbol="smol_jit_test",
        input_buffers=(CBufferMetadata(0, np.dtype("float32")),),
        output_buffers=(CBufferMetadata(1, np.dtype("float32")),),
        compiler_identity="clang|test|native",
        target="native",
        config_identity=compiler._config_identity(compiler.COptions()),
        artifact_identity="0" * 64,
        callable=function,
    )


def test_common_backend_keeps_compile_and_resource_seams() -> None:
    backend = Backend("cpu", "cpu")
    with pytest.raises(NotImplementedError):
        backend.compile(object())  # type: ignore[arg-type]
    assert backend.validate_resource(object(), "cpu") is None
    assert backend.build_bound_replay(object(), object(), object(), object(), {}, ()) is None
    assert backend.clear(object()) is None


def test_c_backend_uses_cpu_schedule_and_idempotent_resource_cleanup() -> None:
    backend = CBackend()
    assert backend.backend_name == "c"
    assert backend.device == "cpu"
    assert backend.schedule_policy is not None and backend.schedule_policy.name == "c"
    resource = _resource()
    backend.validate_resource(resource, "cpu")
    backend.clear(resource)
    backend.clear(resource)
    with pytest.raises(TypeError):
        backend.validate_resource(object(), "cpu")


def test_c_backend_compatibility_signature_tracks_options() -> None:
    backend = CBackend(COptions(replay="auto"))
    signature = backend.compatibility_signature()
    backend.options = COptions(replay="off")
    assert backend.compatibility_signature() != signature


def test_resource_rejects_missing_dtype_and_cross_group_ids() -> None:
    function_type = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p))
    function = function_type(lambda _buffers: 0)
    base = {
        "compiler_identity": "clang|test|native",
        "target": "native",
        "config_identity": compiler._config_identity(compiler.COptions()),
        "artifact_identity": "0" * 64,
        "callable": function,
    }
    missing_dtype = CKernelResource(symbol="smol_jit_test", input_buffers=(CBufferMetadata(0),),
                                    output_buffers=(CBufferMetadata(1, np.dtype("float32")),), **base)
    with pytest.raises(CResourceError, match="metadata"):
        missing_dtype.validate()
    duplicate = CKernelResource(symbol="smol_jit_test",
                                input_buffers=(CBufferMetadata(0, np.dtype("float32")),),
                                output_buffers=(CBufferMetadata(0, np.dtype("float32")),), **base)
    with pytest.raises(CResourceError, match="cross"):
        duplicate.validate()


def test_non_native_endian_metadata_is_rejected() -> None:
    non_native = ">f4" if sys.byteorder == "little" else "<f4"
    with pytest.raises(ValueError, match="endian"):
        CBufferMetadata(0, np.dtype(non_native))


def test_extent_is_preserved_and_derives_nbytes() -> None:
    metadata = CBufferMetadata(3, np.dtype("float32"), extent=7)
    assert metadata.extent == 7 and metadata.nbytes == 28


def test_c_backend_validation_does_not_reprobe() -> None:
    resource = _resource()
    original = compiler.probe_clang
    compiler.probe_clang = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("reprobe"))
    try:
        CBackend().validate_resource(resource, "cpu")
    finally:
        compiler.probe_clang = original
        resource.clear()


def test_c_backend_manifest_seam_rejects_swapped_ids() -> None:
    resource = _resource()
    backend = CBackend()
    with pytest.raises(ValueError, match="input IDs"):
        backend.validate_compiled_program(CompiledProgramManifest(0, (1,), (0,)), resource, "cpu")
    backend.validate_compiled_program(CompiledProgramManifest(0, (0,), (1,)), resource, "cpu")
    resource.clear()


def test_shared_identity_preserves_set_contents_and_kind() -> None:
    assert json_identity({1}) != json_identity({2})
    assert json_identity({1}) != json_identity(frozenset({1}))
    assert json_identity({1, "1"}) != json_identity({"1"})
