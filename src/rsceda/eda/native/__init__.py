"""Native C17 3D Redstone A* router accelerator bridge for ``rsceda.eda``.

Compiles ``astar3d.c``, ``astar3d_heap.c``, and ``astar3d_rules.c`` on demand
into ``build/native/`` via ``rsceda.native_build`` and loads the shared
library through ``ctypes`` with zero third-party dependencies.
"""

from __future__ import annotations

import ctypes
import warnings
from pathlib import Path

from rsceda.native_build import compile_native_library, load_native_cdll

_NATIVE_DIR = Path(__file__).resolve().parent
_SOURCES = (
    _NATIVE_DIR / "astar3d.c",
    _NATIVE_DIR / "astar3d_heap.c",
    _NATIVE_DIR / "astar3d_rules.c",
)
_HEADERS = (_NATIVE_DIR / "astar3d_internal.h",)
_LIB_NAME = "_librsceda_eda_router"
_EXPECTED_ABI_VERSION = 3

# Must stay synchronized with enum definitions in astar3d_internal.h.
BT_GLASS = 0
BT_DUST = 1
BT_REP_N = 2
BT_REP_E = 3
BT_REP_S = 4
BT_REP_W = 5
BT_SOLID = 6
BT_TORCH = 7

RC_OCC = 0
RC_DUST = 1
RC_REP_N = 2
RC_REP_E = 3
RC_REP_S = 4
RC_REP_W = 5
RC_SOLID_TAG = 6
RC_TORCH = 7
RC_NO_SOLID_CUT = 8
RC_STRIDE = 9

ATOM_TAGGED = 1 << 0
ATOM_DIAG = 1 << 1

_CACHED_LIB: ctypes.CDLL | None = None
_LOAD_ATTEMPTED = False
_LOAD_ERROR: str | None = None


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.eda_router_abi_version.argtypes = []
    lib.eda_router_abi_version.restype = ctypes.c_int32

    lib.eda_astar_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.eda_astar_create.restype = ctypes.c_void_p

    lib.eda_astar_destroy.argtypes = [ctypes.c_void_p]
    lib.eda_astar_destroy.restype = None

    lib.eda_astar_route_sink.argtypes = [
        ctypes.c_void_p,  # handle
        ctypes.c_void_p,  # hard_ok
        ctypes.c_void_p,  # fixed_solid
        ctypes.c_void_p,  # fixed_non_glass
        ctypes.c_void_p,  # r_cnt
        ctypes.c_void_p,  # history
        ctypes.c_void_p,  # fb_pen
        ctypes.c_void_p,  # own_block
        ctypes.c_void_p,  # own_dust_seg
        ctypes.c_void_p,  # own_no_solid
        ctypes.c_void_p,  # other_sink_rep
        ctypes.c_int32,   # num_roots
        ctypes.c_void_p,  # roots_data
        ctypes.c_int32,   # tx
        ctypes.c_int32,   # ty
        ctypes.c_int32,   # tz
        ctypes.c_int32,   # req_mode_rep
        ctypes.c_int32,   # req_min_pw
        ctypes.c_int32,   # allow_solid_sink
        ctypes.c_float,   # pres_weight
        ctypes.c_float,   # h_weight
        ctypes.c_int32,   # max_expansions
        ctypes.c_int32,   # max_out_nodes
        ctypes.c_void_p,  # out_nodes
        ctypes.c_void_p,  # out_atom_counts
        ctypes.c_int32,   # max_out_atoms
        ctypes.c_void_p,  # out_atoms
    ]
    lib.eda_astar_route_sink.restype = ctypes.c_int32


def build_native_router(*, force: bool = False) -> Path:
    """Compile the C17 3D A* router into the shared build cache and return its path."""
    return compile_native_library(
        _LIB_NAME,
        _SOURCES,
        headers=_HEADERS,
        include_dirs=(_NATIVE_DIR,),
        force=force,
    )


def load_native_router(*, force_rebuild: bool = False) -> ctypes.CDLL | None:
    """Load (and compile if needed) the native C17 3D A* router shared library."""
    global _CACHED_LIB, _LOAD_ATTEMPTED, _LOAD_ERROR

    if _CACHED_LIB is not None and not force_rebuild:
        return _CACHED_LIB
    if _LOAD_ATTEMPTED and not force_rebuild:
        return None

    _LOAD_ATTEMPTED = True
    try:
        lib = load_native_cdll(
            _LIB_NAME,
            _SOURCES,
            headers=_HEADERS,
            include_dirs=(_NATIVE_DIR,),
            configure_signatures=_configure_signatures,
            abi_fn_name="eda_router_abi_version",
            expected_abi=_EXPECTED_ABI_VERSION,
            force_rebuild=force_rebuild,
        )
        _CACHED_LIB = lib
        _LOAD_ERROR = None
        return lib
    except Exception as exc:  # pragma: no cover - fallback to Python router
        _LOAD_ERROR = str(exc)
        warnings.warn(
            f"Native C17 3D EDA router unavailable ({exc}); falling back to pure-Python router.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


def native_router_error() -> str | None:
    return _LOAD_ERROR
