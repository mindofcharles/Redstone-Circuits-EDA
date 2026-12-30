"""3D multi-bank Z-tiled ultra-dense binary RAM powered by ``rsceda.hdl.tile_blades_z``."""

from __future__ import annotations

from circuits.lib.memory.dense_binary_ram import build_dense_binary_ram
from rsceda.hdl.abutment import tile_blades_z
from rsceda.hdl.module import Module


def _default_banks(num_words: int) -> int:
    if num_words <= 32:
        return 1
    if num_words <= 128:
        return 4
    return max(4, num_words // 32)


def build_dense_binary_ram_banked(
    num_words: int,
    width: int,
    *,
    banks: int | None = None,
) -> Module:
    """Build a 3D multi-bank Z-tiled ultra-dense binary RAM for large capacities.

    Delegates all multi-bank Z-distribution, under-blade bank decoding, and flush top
    ``rdata`` wire-OR synthesis to the generic ``rsceda.hdl.tile_blades_z`` primitive.
    When ``banks == 1``, returns ``build_dense_binary_ram(num_words, width)`` directly.
    """
    if num_words < 2 or (num_words & (num_words - 1)) != 0:
        raise ValueError("num_words must be a power of two >= 2")
    if width < 1:
        raise ValueError("width must be at least 1")

    eff_banks = _default_banks(num_words) if banks is None else banks
    if eff_banks < 1 or (eff_banks & (eff_banks - 1)) != 0 or eff_banks > num_words:
        raise ValueError(f"Invalid banks={eff_banks} for num_words={num_words}")
    if eff_banks == 1:
        return build_dense_binary_ram(num_words, width)

    words_per_bank = num_words // eff_banks
    if words_per_bank < 2:
        raise ValueError("words_per_bank must be at least 2")

    blade = build_dense_binary_ram(words_per_bank, width, has_enable=True)
    return tile_blades_z(
        blade,
        num_banks=eff_banks,
        name=f"dense_bin_ram_banked_{num_words}x{width}_{eff_banks}b",
        enable_port="en",
        addr_bus="addr",
        broadcast_ports=("clk", "we"),
        broadcast_buses=("wdata",),
        glitchfree_names=("we", "wdata"),
        wire_or_outputs=("rdata",),
    )


__all__ = ["build_dense_binary_ram_banked"]
