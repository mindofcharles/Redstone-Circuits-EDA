"""Unified C17 shared-library compiler, ABI validator, and build-cache loader.

Used by both ``rsceda.sim.native`` and ``rsceda.eda.native`` so compiled
native binaries live cleanly under ``build/native/`` instead of polluting source
directories, with symmetric timestamp-based rebuilds and ABI-mismatch recovery.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Iterable

def _find_repo_root() -> Path:
    here = Path(__file__).resolve().parent
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return here.parents[1]


_REPO_ROOT = _find_repo_root()


def shared_lib_suffix() -> str:
    """Return the host platform dynamic library extension."""
    if sys.platform == "darwin":
        return ".dylib"
    if os.name == "nt":
        return ".dll"
    return ".so"


def native_build_dir() -> Path:
    """Return the shared native build cache directory (``build/native``)."""
    env_dir = os.environ.get("RSCEDA_BUILD_DIR")
    if env_dir:
        return Path(env_dir)
    return _REPO_ROOT / "build" / "native"


def find_c_compiler() -> str | None:
    """Locate a C17-capable compiler on the host system."""
    env_cc = os.environ.get("CC")
    candidates: list[str] = []
    if env_cc:
        candidates.append(env_cc)
    candidates.extend(
        [
            "/opt/homebrew/opt/llvm/bin/clang",
            "/usr/local/opt/llvm/bin/clang",
            "clang",
            "cc",
            "gcc",
        ]
    )
    for cand in candidates:
        resolved = (
            shutil.which(cand)
            if not os.path.isabs(cand)
            else (cand if os.path.isfile(cand) else None)
        )
        if resolved:
            return resolved
    return None


def compile_native_library(
    lib_name: str,
    sources: Iterable[Path],
    *,
    headers: Iterable[Path] = (),
    include_dirs: Iterable[Path] = (),
    force: bool = False,
) -> Path:
    """Compile one or more C17 translation units into ``build/native/<lib_name>``."""
    src_list = [Path(p) for p in sources]
    hdr_list = [Path(p) for p in headers]
    if not src_list:
        raise ValueError("compile_native_library requires at least one C source file")
    for p in src_list + hdr_list:
        if not p.is_file():
            raise FileNotFoundError(f"Native C17 source or header not found: {p}")

    out_dir = native_build_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_path = out_dir / f"{lib_name}{shared_lib_suffix()}"

    newest_input = max(p.stat().st_mtime for p in src_list + hdr_list)
    if not force and lib_path.is_file() and lib_path.stat().st_mtime >= newest_input:
        return lib_path

    cc = find_c_compiler()
    if cc is None:
        raise RuntimeError(
            "No C compiler found (checked CC, Homebrew clang, clang, cc, gcc)"
        )

    suffix = shared_lib_suffix()
    fd, tmp_name = tempfile.mkstemp(dir=out_dir, prefix=f"_tmp_{lib_name}_", suffix=suffix)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        cmd: list[str] = [
            cc,
            "-O3",
            "-std=c17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
        ]
        for inc in include_dirs:
            cmd.extend(["-I", str(inc)])
        for src in src_list:
            cmd.append(str(src))
        cmd.extend(["-o", str(tmp_path)])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to compile native library {lib_name} using {cc}:\n"
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        os.replace(tmp_path, lib_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return lib_path


def load_native_cdll(
    lib_name: str,
    sources: Iterable[Path],
    *,
    headers: Iterable[Path] = (),
    include_dirs: Iterable[Path] = (),
    configure_signatures: Callable[[ctypes.CDLL], None],
    abi_fn_name: str,
    expected_abi: int,
    force_rebuild: bool = False,
) -> ctypes.CDLL:
    """Compile (if needed), load, configure, and ABI-verify a native C17 shared library."""
    src_list = [Path(p) for p in sources]
    hdr_list = [Path(p) for p in headers]
    inc_list = [Path(p) for p in include_dirs]

    lib_path = compile_native_library(
        lib_name,
        src_list,
        headers=hdr_list,
        include_dirs=inc_list,
        force=force_rebuild,
    )
    lib = ctypes.CDLL(str(lib_path))
    configure_signatures(lib)
    abi = int(getattr(lib, abi_fn_name)())
    if abi != expected_abi:
        lib_path = compile_native_library(
            lib_name,
            src_list,
            headers=hdr_list,
            include_dirs=inc_list,
            force=True,
        )
        lib = ctypes.CDLL(str(lib_path))
        configure_signatures(lib)
        abi = int(getattr(lib, abi_fn_name)())
        if abi != expected_abi:
            raise RuntimeError(
                f"Native library {lib_name} ABI mismatch: expected {expected_abi}, got {abi}"
            )
    return lib


__all__ = [
    "compile_native_library",
    "find_c_compiler",
    "load_native_cdll",
    "native_build_dir",
    "shared_lib_suffix",
]
