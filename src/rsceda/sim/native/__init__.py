"""Native C17 tick-loop accelerator bridge for ``rsceda.sim.simulator``.

Compiles ``tick_engine.c``, ``sim_queue.c``, and ``sim_eval.c`` on demand into
``build/native/`` via ``rsceda.native_build`` and loads the shared library
through ``ctypes`` with zero third-party dependencies.
"""

from __future__ import annotations

import array
import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from rsceda.native_build import compile_native_library, load_native_cdll
from rsceda.sim.compiler import CompiledCircuit
from rsceda.sim.types import BlockType, ComparatorMode

_NATIVE_DIR = Path(__file__).resolve().parent
_SOURCES = (
    _NATIVE_DIR / "tick_engine.c",
    _NATIVE_DIR / "sim_queue.c",
    _NATIVE_DIR / "sim_eval.c",
)
_HEADERS = (_NATIVE_DIR / "sim_internal.h",)
_LIB_NAME = "_librsceda_sim"
_EXPECTED_ABI_VERSION = 2

# Must stay synchronized with enum definitions in sim_internal.h.
_KIND_MAP: dict[BlockType, int] = {
    BlockType.TORCH: 0,
    BlockType.REPEATER: 1,
    BlockType.COMPARATOR: 2,
    BlockType.LAMP: 3,
    BlockType.LEVER: 4,
    BlockType.BUTTON: 5,
    BlockType.REDSTONE_BLOCK: 6,
    BlockType.SIGNAL_SOURCE: 7,
}

_FLAG_FACES_DIODE = 1 << 0
_FLAG_COMP_SUBTRACT = 1 << 1

SIM_OK = 0
SIM_ERR_TIMEOUT = 1
SIM_ERR_BURNOUT = 2
SIM_ERR_OOM = 3

_CACHED_LIB: ctypes.CDLL | None = None
_LOAD_ATTEMPTED: bool = False
_LOAD_ERROR: str | None = None


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.red_sim_abi_version.argtypes = []
    lib.red_sim_abi_version.restype = ctypes.c_int32

    lib.red_sim_create.argtypes = [
        ctypes.c_int32,   # num_nodes
        ctypes.c_void_p,  # kind
        ctypes.c_void_p,  # flags
        ctypes.c_void_p,  # param
        ctypes.c_void_p,  # comp_direct
        ctypes.c_void_p,  # comp_through
        ctypes.c_void_p,  # init_outputs
        ctypes.c_int32,   # num_in1
        ctypes.c_void_p,  # in1_off
        ctypes.c_void_p,  # in1_src
        ctypes.c_void_p,  # in1_w
        ctypes.c_int32,   # num_in2
        ctypes.c_void_p,  # in2_off
        ctypes.c_void_p,  # in2_src
        ctypes.c_void_p,  # in2_w
        ctypes.c_int32,   # num_dep
        ctypes.c_void_p,  # dep_off
        ctypes.c_void_p,  # dep_dst
        ctypes.c_uint8,   # raise_on_burnout
    ]
    lib.red_sim_create.restype = ctypes.c_void_p

    lib.red_sim_destroy.argtypes = [ctypes.c_void_p]
    lib.red_sim_destroy.restype = None

    lib.red_sim_set_lever.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint8]
    lib.red_sim_set_lever.restype = None

    lib.red_sim_press_button.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.red_sim_press_button.restype = None

    lib.red_sim_step_gt.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    lib.red_sim_step_gt.restype = ctypes.c_int32

    lib.red_sim_run_until_stable.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.red_sim_run_until_stable.restype = ctypes.c_int32

    lib.red_sim_game_tick.argtypes = [ctypes.c_void_p]
    lib.red_sim_game_tick.restype = ctypes.c_int64

    lib.red_sim_pending_count.argtypes = [ctypes.c_void_p]
    lib.red_sim_pending_count.restype = ctypes.c_int32

    lib.red_sim_outputs_ptr.argtypes = [ctypes.c_void_p]
    lib.red_sim_outputs_ptr.restype = ctypes.c_void_p

    lib.red_sim_lamp_lit_ptr.argtypes = [ctypes.c_void_p]
    lib.red_sim_lamp_lit_ptr.restype = ctypes.c_void_p

    lib.red_sim_locked_ptr.argtypes = [ctypes.c_void_p]
    lib.red_sim_locked_ptr.restype = ctypes.c_void_p

    lib.red_sim_burnout_count.argtypes = [ctypes.c_void_p]
    lib.red_sim_burnout_count.restype = ctypes.c_int32

    lib.red_sim_get_burnout.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.red_sim_get_burnout.restype = ctypes.c_int32


def build_native_library(*, force: bool = False) -> Path:
    """Compile the C17 tick engine into the shared build cache and return its path."""
    return compile_native_library(
        _LIB_NAME,
        _SOURCES,
        headers=_HEADERS,
        include_dirs=(_NATIVE_DIR,),
        force=force,
    )


def load_native_library(*, force_rebuild: bool = False) -> ctypes.CDLL:
    """Load (and compile if needed) the native C17 tick engine shared library."""
    global _CACHED_LIB, _LOAD_ATTEMPTED, _LOAD_ERROR

    if _CACHED_LIB is not None and not force_rebuild:
        return _CACHED_LIB

    _LOAD_ATTEMPTED = True
    try:
        lib = load_native_cdll(
            _LIB_NAME,
            _SOURCES,
            headers=_HEADERS,
            include_dirs=(_NATIVE_DIR,),
            configure_signatures=_configure_signatures,
            abi_fn_name="red_sim_abi_version",
            expected_abi=_EXPECTED_ABI_VERSION,
            force_rebuild=force_rebuild,
        )
        _CACHED_LIB = lib
        _LOAD_ERROR = None
        return lib
    except Exception as exc:
        _LOAD_ERROR = str(exc)
        raise


def is_native_available() -> bool:
    """Return True if the native C17 tick engine can be loaded on this host."""
    try:
        load_native_library()
        return True
    except Exception:
        return False


def native_load_error() -> str | None:
    """Return the last native load/build error message, or None if available."""
    if not _LOAD_ATTEMPTED:
        is_native_available()
    return _LOAD_ERROR


@dataclass(frozen=True)
class PackedCircuitCSR:
    """Flat contiguous CSR arrays ready for zero-copy transfer into ``red_sim_create``."""

    num_nodes: int
    kind: array.array
    flags: array.array
    param: array.array
    comp_direct: array.array
    comp_through: array.array
    init_outputs: array.array
    in1_off: array.array
    in1_src: array.array
    in1_w: array.array
    in2_off: array.array
    in2_src: array.array
    in2_w: array.array
    dep_off: array.array
    dep_dst: array.array


def pack_compiled_circuit(circuit: CompiledCircuit) -> PackedCircuitCSR:
    """Pack a CompiledCircuit's static graph into flat C-compatible CSR arrays."""
    cached = getattr(circuit, "_native_csr_cache", None)
    if cached is not None:
        return cached

    nodes = circuit.nodes
    n = len(nodes)
    kind_list = [0] * n
    flags_list = [0] * n
    param_list = [0] * n
    cd_list = [-1] * n
    ct_list = [-1] * n
    init_out_list = [0] * n

    in1_off_list = [0] * (n + 1)
    in1_src_list: list[int] = []
    in1_w_list: list[int] = []

    in2_off_list = [0] * (n + 1)
    in2_src_list: list[int] = []
    in2_w_list: list[int] = []

    dep_off_list = [0] * (n + 1)
    dep_dst_list: list[int] = []

    kind_map = _KIND_MAP
    append_in1_src = in1_src_list.append
    append_in1_w = in1_w_list.append
    append_in2_src = in2_src_list.append
    append_in2_w = in2_w_list.append
    extend_dep = dep_dst_list.extend

    for idx, node in enumerate(nodes):
        block = node.block
        bkind = block.kind
        kind_list[idx] = kind_map[bkind]

        fl = _FLAG_FACES_DIODE if node.faces_diode else 0
        if bkind is BlockType.TORCH:
            init_out_list[idx] = 15
            for src, w in node.host_inputs:
                append_in1_src(src)
                append_in1_w(w)
        elif bkind is BlockType.REPEATER:
            param_list[idx] = 2 * block.delay
            for src, w in node.rear_inputs:
                append_in1_src(src)
                append_in1_w(w)
            for src, w in node.lock_inputs:
                append_in2_src(src)
                append_in2_w(w)
        elif bkind is BlockType.COMPARATOR:
            if block.mode is ComparatorMode.SUBTRACT:
                fl |= _FLAG_COMP_SUBTRACT
            if node.comparator_direct_level is not None:
                cd_list[idx] = node.comparator_direct_level
            if node.comparator_through_level is not None:
                ct_list[idx] = node.comparator_through_level
            for src, w in node.rear_inputs:
                append_in1_src(src)
                append_in1_w(w)
            for src, w in node.side_inputs:
                append_in2_src(src)
                append_in2_w(w)
        elif bkind is BlockType.LAMP:
            for src, w in node.lamp_inputs:
                append_in1_src(src)
                append_in1_w(w)
        elif bkind is BlockType.LEVER:
            init_out_list[idx] = 15 if block.powered else 0
        elif bkind is BlockType.BUTTON:
            param_list[idx] = block.pulse_gt
        elif bkind is BlockType.REDSTONE_BLOCK:
            init_out_list[idx] = 15
        elif bkind is BlockType.SIGNAL_SOURCE:
            init_out_list[idx] = block.level

        flags_list[idx] = fl
        in1_off_list[idx + 1] = len(in1_src_list)
        in2_off_list[idx + 1] = len(in2_src_list)
        extend_dep(node.dependents)
        dep_off_list[idx + 1] = len(dep_dst_list)

    packed = PackedCircuitCSR(
        num_nodes=n,
        kind=array.array("B", kind_list),
        flags=array.array("B", flags_list),
        param=array.array("i", param_list),
        comp_direct=array.array("b", cd_list),
        comp_through=array.array("b", ct_list),
        init_outputs=array.array("B", init_out_list),
        in1_off=array.array("i", in1_off_list),
        in1_src=array.array("i", in1_src_list),
        in1_w=array.array("B", in1_w_list),
        in2_off=array.array("i", in2_off_list),
        in2_src=array.array("i", in2_src_list),
        in2_w=array.array("B", in2_w_list),
        dep_off=array.array("i", dep_off_list),
        dep_dst=array.array("i", dep_dst_list),
    )
    setattr(circuit, "_native_csr_cache", packed)
    return packed


def _arr_ptr(arr: array.array) -> int | None:
    return arr.buffer_info()[0] if len(arr) > 0 else None


class NativeSimHandle:
    """RAII wrapper around a heap-allocated C ``RedSim`` instance."""

    def __init__(self, circuit: CompiledCircuit, *, raise_on_burnout: bool = False) -> None:
        self._lib = load_native_library()
        packed = pack_compiled_circuit(circuit)
        self.num_nodes = packed.num_nodes
        handle = self._lib.red_sim_create(
            packed.num_nodes,
            _arr_ptr(packed.kind),
            _arr_ptr(packed.flags),
            _arr_ptr(packed.param),
            _arr_ptr(packed.comp_direct),
            _arr_ptr(packed.comp_through),
            _arr_ptr(packed.init_outputs),
            len(packed.in1_src),
            _arr_ptr(packed.in1_off),
            _arr_ptr(packed.in1_src),
            _arr_ptr(packed.in1_w),
            len(packed.in2_src),
            _arr_ptr(packed.in2_off),
            _arr_ptr(packed.in2_src),
            _arr_ptr(packed.in2_w),
            len(packed.dep_dst),
            _arr_ptr(packed.dep_off),
            _arr_ptr(packed.dep_dst),
            1 if raise_on_burnout else 0,
        )
        if not handle:
            raise MemoryError("Failed to allocate native RedSim instance")
        self._handle: int | None = int(handle)

        # Direct zero-copy ctypes views into C-owned dynamic state arrays.
        n = self.num_nodes
        if n > 0:
            arr_t = ctypes.c_uint8 * n
            self.outputs: Sequence[int] = arr_t.from_address(
                int(self._lib.red_sim_outputs_ptr(self._handle))
            )
            self.lamp_lit: Sequence[int] = arr_t.from_address(
                int(self._lib.red_sim_lamp_lit_ptr(self._handle))
            )
            self.locked: Sequence[int] = arr_t.from_address(
                int(self._lib.red_sim_locked_ptr(self._handle))
            )
        else:
            self.outputs = ()
            self.lamp_lit = ()
            self.locked = ()

    def set_lever(self, node_id: int, powered: bool) -> None:
        self._lib.red_sim_set_lever(self._handle, node_id, 1 if powered else 0)

    def press_button(self, node_id: int) -> None:
        self._lib.red_sim_press_button(self._handle, node_id)

    def step_gt(self, count: int) -> int:
        return int(self._lib.red_sim_step_gt(self._handle, count))

    def run_until_stable(self, max_gt: int) -> tuple[int, int]:
        elapsed = ctypes.c_int64(0)
        status = int(
            self._lib.red_sim_run_until_stable(
                self._handle, max_gt, ctypes.byref(elapsed)
            )
        )
        return status, int(elapsed.value)

    @property
    def game_tick(self) -> int:
        return int(self._lib.red_sim_game_tick(self._handle))

    @property
    def pending_count(self) -> int:
        return int(self._lib.red_sim_pending_count(self._handle))

    def burnout_count(self) -> int:
        return int(self._lib.red_sim_burnout_count(self._handle))

    def get_burnout(self, index: int) -> tuple[int, int, int]:
        nid = ctypes.c_int32(0)
        gt = ctypes.c_int64(0)
        toggles = ctypes.c_int32(0)
        ok = int(
            self._lib.red_sim_get_burnout(
                self._handle,
                index,
                ctypes.byref(nid),
                ctypes.byref(gt),
                ctypes.byref(toggles),
            )
        )
        if not ok:
            raise IndexError(f"Burnout index {index} out of range")
        return int(nid.value), int(gt.value), int(toggles.value)

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None:
            self.outputs = ()
            self.lamp_lit = ()
            self.locked = ()
            self._handle = None
            self._lib.red_sim_destroy(handle)

    def __del__(self) -> None:
        self.close()


__all__ = [
    "NativeSimHandle",
    "PackedCircuitCSR",
    "SIM_ERR_BURNOUT",
    "SIM_ERR_OOM",
    "SIM_ERR_TIMEOUT",
    "SIM_OK",
    "build_native_library",
    "is_native_available",
    "load_native_library",
    "native_load_error",
    "pack_compiled_circuit",
]
