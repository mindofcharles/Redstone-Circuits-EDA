"""Pure structural logic netlists for automated 3D Redstone synthesis.

Every builder in this module defines only logical connectivity between standard cells
from ``circuits.stdcells`` with zero hard-coded 3D coordinates. The 3D EDA compiler
(``rsceda.eda.compile_netlist_3d``) automatically places, routes, and verifies
each netlist into a dense three-dimensional Redstone block.
"""

from __future__ import annotations

from rsceda.eda.compiler import CompileResult, compile_netlist_3d
from rsceda.eda.netlist import Netlist
from rsceda.eda.stdcell import StdCellLibrary
from circuits.stdcells.library import build_default_stdcell_library


def build_full_adder_netlist(name: str = "full_adder") -> Netlist:
    """Build a 1-bit full adder netlist from two ``HA`` cells and one ``OR2`` cell."""
    nl = Netlist(name)
    [a] = nl.add_input("a", 1)
    [b] = nl.add_input("b", 1)
    [cin] = nl.add_input("cin", 1)
    h1 = nl.add_cell("HA", inputs={"a": a, "b": b}, outputs=("sum", "cout"), name="ha1")
    h2 = nl.add_cell("HA", inputs={"a": h1["sum"], "b": cin}, outputs=("sum", "cout"), name="ha2")
    cout = nl.gate("OR2", a=h1["cout"], b=h2["cout"], name="or1")
    nl.add_output("sum", h2["sum"])
    nl.add_output("cout", cout)
    return nl


def build_decoder_netlist(addr_bits: int, name: str | None = None) -> Netlist:
    """Build an ``N``-to-``2**N`` one-hot binary decoder netlist (supports ``addr_bits >= 2``)."""
    if addr_bits < 2:
        raise ValueError("Decoder requires at least 2 address bits")
    nl = Netlist(name or f"decoder_{addr_bits}to{1 << addr_bits}")
    addr = nl.add_input("addr", addr_bits)
    inv = [nl.gate("NOT", a=addr[i], name=f"inv_{i}") for i in range(addr_bits)]

    # Build binary AND2 tree recursively to keep fanout and depth balanced
    terms = [inv[0], addr[0]]
    for bit in range(1, addr_bits):
        next_terms: list[str] = []
        hi_sigs = (inv[bit], addr[bit])
        for hi_val, hi_net in enumerate(hi_sigs):
            for lo_idx, lo_net in enumerate(terms):
                idx = (hi_val << bit) | lo_idx
                prefix = "y" if bit == addr_bits - 1 else f"p{bit}"
                next_terms.append(
                    nl.gate("AND2", a=lo_net, b=hi_net, name=f"{prefix}_{idx}")
                )
        terms = next_terms

    nl.add_output("y", terms)
    return nl


def build_adder_netlist(width: int, name: str | None = None) -> Netlist:
    """Build a ``width``-bit ripple-carry adder netlist with ``a``, ``b``, ``cin`` -> ``sum``, ``cout``."""
    if width < 1:
        raise ValueError("Adder width must be at least 1")
    nl = Netlist(name or f"adder_{width}b")
    a_bits = nl.add_input("a", width)
    b_bits = nl.add_input("b", width)
    [carry] = nl.add_input("cin", 1)

    sum_bits: list[str] = []
    for i in range(width):
        h1 = nl.add_cell(
            "HA",
            inputs={"a": a_bits[i], "b": b_bits[i]},
            outputs=("sum", "cout"),
            name=f"ha1_{i}",
            slice_idx=i,
        )
        h2 = nl.add_cell(
            "HA",
            inputs={"a": h1["sum"], "b": carry},
            outputs=("sum", "cout"),
            name=f"ha2_{i}",
            slice_idx=i,
        )
        carry = nl.gate("OR2", a=h1["cout"], b=h2["cout"], name=f"co_{i}", slice_idx=i)
        sum_bits.append(h2["sum"])

    nl.add_output("sum", sum_bits)
    nl.add_output("cout", carry)
    return nl


def build_alu_netlist(width: int = 4, name: str | None = None) -> Netlist:
    """Build a ``width``-bit 4-operation ALU netlist (``ADD``, ``SUB``, ``AND``, ``XOR``).

    Operation encoding on 2-bit ``op`` input:
    - ``0`` (``00``): ``a + b`` (unsigned addition, ``cout`` = carry out)
    - ``1`` (``01``): ``a - b`` (two's-complement subtraction, ``cout`` = not-borrow)
    - ``2`` (``10``): ``a & b`` (bitwise AND)
    - ``3`` (``11``): ``a ^ b`` (bitwise XOR)

    Also produces ``zero`` (1 when ``y == 0``) using a balanced ``OR2`` + ``NOR2`` tree.
    """
    if width < 2:
        raise ValueError("ALU width must be at least 2")
    nl = Netlist(name or f"alu_{width}b")
    a_bits = nl.add_input("a", width)
    b_bits = nl.add_input("b", width)
    op = nl.add_input("op", 2)

    # sub_en = op[0] & ~op[1] -> active only for SUB (op == 1)
    sub_en = nl.gate("SUB", a=op[0], b=op[1], name="sub_en")
    carry = sub_en
    y_bits: list[str] = []

    for i in range(width):
        b_eff = nl.gate("XOR2", a=b_bits[i], b=sub_en, name=f"bx_{i}", slice_idx=i)
        h1 = nl.add_cell(
            "HA",
            inputs={"a": a_bits[i], "b": b_eff},
            outputs=("sum", "cout"),
            name=f"ha1_{i}",
            slice_idx=i,
        )
        h2 = nl.add_cell(
            "HA",
            inputs={"a": h1["sum"], "b": carry},
            outputs=("sum", "cout"),
            name=f"ha2_{i}",
            slice_idx=i,
        )
        carry = nl.gate("OR2", a=h1["cout"], b=h2["cout"], name=f"co_{i}", slice_idx=i)
        # When op[1]=1, sub_en=0 -> b_eff=b[i], so h1.cout = a&b and h1.sum = a^b!
        log_i = nl.gate(
            "MUX2",
            a=h1["cout"],
            b=h1["sum"],
            sel=op[0],
            name=f"mlog_{i}",
            slice_idx=i,
        )
        res_i = nl.gate(
            "MUX2",
            a=h2["sum"],
            b=log_i,
            sel=op[1],
            name=f"mres_{i}",
            slice_idx=i,
        )
        y_bits.append(res_i)

    # Balanced zero flag reduction tree (OR2 stages terminated with NOR2)
    cur = list(y_bits)
    stage = 0
    while len(cur) > 2:
        nxt: list[str] = []
        for j in range(0, len(cur), 2):
            if j + 1 < len(cur):
                nxt.append(nl.gate("OR2", a=cur[j], b=cur[j + 1], name=f"nz_s{stage}_{j // 2}"))
            else:
                nxt.append(cur[j])
        cur = nxt
        stage += 1
    zero = nl.gate("NOR2", a=cur[0], b=cur[1], name="zero_g")

    nl.add_output("y", y_bits)
    nl.add_output("cout", carry)
    nl.add_output("zero", zero)
    return nl


def synthesize_full_adder_3d(
    lib: StdCellLibrary | None = None,
    *,
    verify: bool = True,
    tighten: bool = True,
) -> CompileResult:
    """Synthesize and optionally verify a dense 3D 1-bit full adder."""
    cell_lib = lib or build_default_stdcell_library()
    nl = build_full_adder_netlist()
    vecs = (
        [{"a": a, "b": b, "cin": c} for a in range(2) for b in range(2) for c in range(2)]
        if verify
        else None
    )
    return compile_netlist_3d(
        nl,
        cell_lib,
        tighten=tighten,
        tighten_rounds=4,
        verify_vectors=vecs,
    )


def synthesize_decoder_3d(
    addr_bits: int,
    lib: StdCellLibrary | None = None,
    *,
    verify: bool = True,
    tighten: bool = True,
) -> CompileResult:
    """Synthesize and optionally verify a dense 3D ``addr_bits``-to-``2**addr_bits`` decoder."""
    cell_lib = lib or build_default_stdcell_library()
    nl = build_decoder_netlist(addr_bits)
    vecs = [{"addr": v} for v in range(1 << addr_bits)] if verify else None
    return compile_netlist_3d(
        nl,
        cell_lib,
        tighten=tighten,
        tighten_rounds=4,
        verify_vectors=vecs,
    )


def synthesize_adder_3d(
    width: int,
    lib: StdCellLibrary | None = None,
    *,
    verify: bool = True,
    tighten: bool = True,
) -> CompileResult:
    """Synthesize and optionally verify a dense 3D ``width``-bit ripple-carry adder."""
    cell_lib = lib or build_default_stdcell_library()
    nl = build_adder_netlist(width)
    vecs = None
    if verify:
        mask = (1 << width) - 1
        samples = [
            (0, 0, 0),
            (0, 0, 1),
            (mask, 0, 1),
            (mask, mask, 0),
            (mask, mask, 1),
            (0xAA & mask, 0x55 & mask, 0),
            (0xAA & mask, 0x55 & mask, 1),
            (0x37 & mask, 0x69 & mask, 0),
            (0x37 & mask, 0x69 & mask, 1),
            (1, mask >> 1, 0),
            (1, mask >> 1, 1),
            (0x0F & mask, 0xF1 & mask, 0),
        ]
        vecs = [{"a": a, "b": b, "cin": cin} for a, b, cin in samples]
    return compile_netlist_3d(
        nl,
        cell_lib,
        tighten=tighten,
        tighten_rounds=2 if width >= 8 else 4,
        verify_vectors=vecs,
    )


def synthesize_alu_3d(
    width: int = 4,
    lib: StdCellLibrary | None = None,
    *,
    verify: bool = True,
    tighten: bool = True,
) -> CompileResult:
    """Synthesize and optionally verify a dense 3D ``width``-bit 4-operation ALU."""
    cell_lib = lib or build_default_stdcell_library()
    nl = build_alu_netlist(width)
    vecs = None
    if verify:
        mask = (1 << width) - 1
        pairs = [
            (0, 0),
            (5 & mask, 3 & mask),
            (mask, 1),
            (0xA & mask, 0xA & mask),
            (7 & mask, 12 & mask),
            (9 & mask, 6 & mask),
            (mask, mask),
            ((1 << (width - 1)), (1 << (width - 1))),
        ]
        vecs = [{"a": a, "b": b, "op": op} for op in range(4) for a, b in pairs]
    return compile_netlist_3d(
        nl,
        cell_lib,
        tighten=tighten,
        tighten_rounds=2,
        verify_vectors=vecs,
    )
