"""Generic 3D multi-bank Z-tiler for enable-gated vertical Redstone blades."""

from __future__ import annotations

from typing import Callable, Sequence

from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, BlockType, Direction, Vec3


def place_z_torch_lane(
    m: Module,
    *,
    x: int,
    z_in: int,
    num_banks: int,
    z_pitch: int,
    net: str,
    target_nets: Sequence[str | None],
    tap_banks: Sequence[int] | None = None,
) -> Vec3:
    """Place an ``x_pitch = 1`` safe Z-distribution lane on ``y = -1`` with 1-torch bank taps.

    ``tap_banks`` selects which banks receive vertical taps (defaults to all ``0..num_banks-1``).
    Returns the external input repeater position at ``(x, -1, z_in - 6)``.
    """
    z0 = z_in - 6
    active = set(range(num_banks) if tap_banks is None else tap_banks)
    last_bank = max(active) if active else 0

    m.set_block((x, -2, z0), Block.glass())
    m.set_block((x, -1, z0), Block.repeater(Direction.SOUTH, delay=1), net=net)
    m.set_block((x, -1, z0 + 1), Block.solid(), net=net)
    m.set_block((x, -1, z0 + 2), Block.torch(Direction.NORTH), net=net)
    for zz in (z0 + 3, z0 + 4):
        m.set_block((x, -2, zz), Block.glass())
        m.set_block((x, -1, zz), Block.repeater(Direction.SOUTH, delay=1), net=net)

    for b in range(last_bank + 1):
        z_tap = b * z_pitch + z_in - 1
        if b in active:
            m.set_block((x, -1, z_tap), Block.solid(), net=net)
            m.set_block((x, 0, z_tap), Block.torch(Direction.DOWN), net=net)
            m.set_block((x, 1, z_tap), Block.solid(), net=net)
            if b < len(target_nets) and target_nets[b] is not None:
                m.allow_net_coupling(net, target_nets[b])  # type: ignore[arg-type]
        else:
            m.set_block((x, -2, z_tap), Block.glass())
            m.set_block((x, -1, z_tap), Block.repeater(Direction.SOUTH, delay=1), net=net)

        if b < last_bank:
            z_next_tap = (b + 1) * z_pitch + z_in - 1
            for zz in range(z_tap + 1, z_next_tap):
                m.set_block((x, -2, zz), Block.glass())
                m.set_block((x, -1, zz), Block.repeater(Direction.SOUTH, delay=1), net=net)

    return Vec3(x, -1, z0)


def place_z_glitchfree_1wide_lane(
    m: Module,
    *,
    x: int,
    z_in: int,
    num_banks: int,
    z_pitch: int,
    net: str,
    target_nets: Sequence[str | None],
) -> Vec3:
    """Place a strictly 1-wide zero-torch glitch-free Z-distribution lane on ``y = -1``."""
    z0 = z_in - 6
    for zz in range(z0, z_in - 2):
        m.set_block((x, -2, zz), Block.glass())
        m.set_block((x, -1, zz), Block.repeater(Direction.SOUTH, delay=1), net=net)

    for b in range(num_banks):
        z_tap = b * z_pitch + z_in - 1
        m.set_block((x, -1, z_tap - 1), Block.solid(), net=net)
        m.set_block((x, 0, z_tap - 1), Block.dust(), net=net)
        m.set_block((x, 0, z_tap), Block.glass())
        m.set_block((x, 1, z_tap), Block.dust(), net=net)
        if b < len(target_nets) and target_nets[b] is not None:
            m.allow_net_coupling(net, target_nets[b])  # type: ignore[arg-type]

        if b < num_banks - 1:
            z_next_solid = (b + 1) * z_pitch + z_in - 2
            for zz in range(z_tap, z_next_solid):
                m.set_block((x, -2, zz), Block.glass())
                m.set_block((x, -1, zz), Block.repeater(Direction.SOUTH, delay=1), net=net)

    return Vec3(x, -1, z0)


def _place_under_bank_decoder(
    m: Module,
    *,
    num_banks: int,
    z_in: int,
    z_pitch: int,
    x_en: int,
    en_target_nets: Sequence[str | None],
) -> list[Vec3]:
    """Place a 4-wide/bit bank-select decoder on ``y = -5 .. -3`` directly under tiled blades."""
    bank_bits = num_banks.bit_length() - 1
    z0 = z_in - 6
    z_end = (num_banks - 1) * z_pitch + z_in - 1
    x_rail0 = x_en + 2
    addr_hi_positions: list[Vec3] = []

    for k in range(bank_bits):
        x_t = x_rail0 + 4 * k
        t_net = f"baddr_t_{k}"
        n_net = f"baddr_n_{k}"
        m.allow_net_coupling(t_net, n_net)

        for zz in (z0, z0 + 1):
            m.set_block((x_t, -4, zz), Block.solid(), allow_shared_solid=True)
            m.set_block((x_t, -3, zz), Block.repeater(Direction.SOUTH, delay=1), net=t_net)
        m.set_block((x_t, -3, z0 + 2), Block.solid(), net=t_net)
        m.set_block((x_t, -4, z0 + 3), Block.solid(), allow_shared_solid=True)
        m.set_block((x_t, -3, z0 + 3), Block.repeater(Direction.SOUTH, delay=1), net=t_net)
        m.set_block((x_t, -4, z0 + 4), Block.solid(), allow_shared_solid=True)
        m.set_block((x_t, -3, z0 + 4), Block.dust(), net=t_net)

        # Complement ~A_k via TORCH(WEST) at (x_t + 1, -3, z0 + 2)
        m.set_block((x_t + 1, -4, z0 + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((x_t + 1, -3, z0 + 2), Block.torch(Direction.WEST), net=n_net)
        m.set_block((x_t + 2, -4, z0 + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((x_t + 2, -3, z0 + 2), Block.dust(), net=n_net)
        m.set_block((x_t + 2, -4, z0 + 3), Block.solid(), allow_shared_solid=True)
        m.set_block((x_t + 2, -3, z0 + 3), Block.repeater(Direction.SOUTH, delay=1), net=n_net)
        m.set_block((x_t + 2, -4, z0 + 4), Block.solid(), allow_shared_solid=True)
        m.set_block((x_t + 2, -3, z0 + 4), Block.dust(), net=n_net)

        for rx, rnet in ((x_t, t_net), (x_t + 2, n_net)):
            dist = 1
            for zz in range(z_in - 1, z_end + 1):
                m.set_block((rx, -4, zz), Block.solid(), net=rnet)
                is_tap = (zz - (z_in - 1)) % z_pitch == 0
                if not is_tap and dist >= 9 and zz < z_end:
                    m.set_block((rx, -3, zz), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
                    dist = 0
                else:
                    m.set_block((rx, -3, zz), Block.dust(), net=rnet)
                    dist += 1
        addr_hi_positions.append(Vec3(x_t, -3, z0))

    x_bar_end = x_rail0 + 4 * bank_bits - 2
    for b in range(num_banks):
        z_tap = b * z_pitch + z_in - 1
        nb_net = f"nbank_{b}"
        if en_target_nets[b] is not None:
            m.allow_net_coupling(nb_net, en_target_nets[b])  # type: ignore[arg-type]

        dist = 0
        for xx in range(x_bar_end, x_en + 1, -1):
            m.set_block((xx, -6, z_tap), Block.solid(), allow_shared_solid=True)
            if (xx - x_rail0) % 4 == 3 and dist >= 10 and xx > x_en + 2:
                m.set_block((xx, -5, z_tap), Block.repeater(Direction.WEST, delay=1), net=nb_net)
                dist = 0
            else:
                m.set_block((xx, -5, z_tap), Block.dust(), net=nb_net)
                dist += 1

        for k in range(bank_bits):
            x_t = x_rail0 + 4 * k
            bit_val = (b >> k) & 1
            if bit_val == 1:
                m.set_block((x_t + 1, -4, z_tap), Block.torch(Direction.WEST), net=nb_net)
                m.allow_net_coupling(f"baddr_t_{k}", nb_net)
            else:
                m.set_block((x_t + 1, -4, z_tap), Block.torch(Direction.EAST), net=nb_net)
                m.allow_net_coupling(f"baddr_n_{k}", nb_net)

        m.set_block((x_en + 1, -6, z_tap), Block.solid(), allow_shared_solid=True)
        m.set_block((x_en + 1, -5, z_tap), Block.repeater(Direction.WEST, delay=1), net=nb_net)
        for yt in (-5, -3, -1, 1):
            m.set_block((x_en, yt, z_tap), Block.solid(), net=nb_net)
        for yt in (-4, -2, 0):
            m.set_block((x_en, yt, z_tap), Block.torch(Direction.DOWN), net=nb_net)

    return addr_hi_positions


def tile_blades_z(
    blade_factory: Module | Callable[[int], Module],
    *,
    num_banks: int,
    name: str,
    enable_port: str = "en",
    addr_bus: str = "addr",
    broadcast_ports: Sequence[str] = (),
    broadcast_buses: Sequence[str] = (),
    glitchfree_names: Sequence[str] = (),
    wire_or_outputs: Sequence[str] = ("rdata",),
) -> Module:
    """Tile ``num_banks`` enable-gated vertical blade modules along Z into a 3D multi-bank array.

    Every blade must follow the standard vertical-blade pin contract:
    - Input pins sit on ``y = 1, z = lo.z`` facing ``SOUTH``.
    - Output buses in ``wire_or_outputs`` sit on top at ``z = hi.z`` facing ``SOUTH``
      (``REPEATER(SOUTH)`` fed by ``DUST`` at ``z = hi.z - 1``) and emit ``0`` when
      ``enable_port == 0`` so banks wire-OR cleanly with zero extra height.
    - ``blade_factory`` may be a reusable ``Module`` (RAM) or ``callable(bank_idx)`` (ROM).
    """
    if num_banks < 2 or (num_banks & (num_banks - 1)) != 0:
        raise ValueError("num_banks must be a power of two >= 2")

    blades = [
        blade_factory(b) if callable(blade_factory) else blade_factory
        for b in range(num_banks)
    ]
    b0 = blades[0]
    bounds0 = b0.bounds()
    if bounds0 is None:
        raise ValueError("Cannot tile empty blade module")
    lo0, hi0 = bounds0
    z_in = lo0.z
    z_out = hi0.z
    z_pitch = (hi0.z - lo0.z + 1) + 2
    x_en = b0.ports[enable_port].pos.x
    gf_set = set(glitchfree_names)

    m = Module(name)
    insts = [m.place(blades[b], at=(0, 0, b * z_pitch), name=f"bank_{b}") for b in range(num_banks)]

    def _pin_nets(pos_fn: Callable[[Module], Vec3]) -> list[str | None]:
        out: list[str | None] = []
        for b, bm in enumerate(blades):
            n = bm._nets.get(pos_fn(bm))
            out.append(f"bank_{b}.{n}" if n is not None else None)
        return out

    def _place_lane(x: int, net: str, targets: list[str | None], glitchfree: bool) -> Vec3:
        if glitchfree:
            return place_z_glitchfree_1wide_lane(
                m, x=x, z_in=z_in, num_banks=num_banks, z_pitch=z_pitch, net=net, target_nets=targets
            )
        return place_z_torch_lane(
            m, x=x, z_in=z_in, num_banks=num_banks, z_pitch=z_pitch, net=net, target_nets=targets
        )

    for pname in broadcast_ports:
        p0 = b0.ports[pname].pos
        targets = _pin_nets(lambda bm, pn=pname: bm.ports[pn].pos)
        in_pos = _place_lane(p0.x, f"bus_{pname}", targets, glitchfree=(pname in gf_set))
        m.add_port(pname, in_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)

    addr_lo_positions: list[Vec3] = []
    for bname in (addr_bus, *broadcast_buses):
        bus0 = b0.buses[bname]
        positions: list[Vec3] = []
        for idx, pin in enumerate(bus0.positions):
            targets = _pin_nets(lambda bm, bn=bname, i=idx: bm.buses[bn].positions[i])
            in_pos = _place_lane(pin.x, f"bus_{bname}_{idx}", targets, glitchfree=(bname in gf_set))
            positions.append(in_pos)
        if bname == addr_bus:
            addr_lo_positions = positions
        else:
            m.add_bus(bname, positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)

    en_targets = _pin_nets(lambda bm: bm.ports[enable_port].pos)
    addr_hi_positions = _place_under_bank_decoder(
        m,
        num_banks=num_banks,
        z_in=z_in,
        z_pitch=z_pitch,
        x_en=x_en,
        en_target_nets=en_targets,
    )
    m.add_bus(addr_bus, addr_lo_positions + addr_hi_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)

    for out_name in wire_or_outputs:
        bus0 = b0.buses[out_name]
        for idx, pin in enumerate(bus0.positions):
            xb, yb = pin.x, pin.y
            for b in range(num_banks - 1):
                z_from = b * z_pitch + z_out
                z_to = (b + 1) * z_pitch + (z_out - 1)
                link_net = f"wor_{out_name}_b{b}_i{idx}"
                n_prev = blades[b]._nets.get(blades[b].buses[out_name].positions[idx])
                n_next = blades[b + 1]._nets.get(blades[b + 1].buses[out_name].positions[idx])
                if n_prev is not None:
                    m.allow_net_coupling(f"bank_{b}.{n_prev}", link_net)
                if n_next is not None:
                    m.allow_net_coupling(link_net, f"bank_{b + 1}.{n_next}")
                dist = 0
                for zz in range(z_from + 1, z_to):
                    if zz == z_to - 1 and m.get_block((xb, yb - 1, zz)).kind is BlockType.DUST:
                        # Next bank's R_bus ascends through (xb, yb - 1, zz): bridge over it with
                        # GLASS(xb, yb, zz) + REP(S)(xb, yb+1, zz) -> SOLID(xb, yb+1, z_to) powering DUST(xb, yb, z_to)!
                        m.set_block((xb, yb, zz - 1), Block.glass(), allow_overwrite=True)
                        m.set_block((xb, yb + 1, zz - 1), Block.dust(), net=link_net)
                        m.set_block((xb, yb, zz), Block.glass())
                        m.set_block((xb, yb + 1, zz), Block.repeater(Direction.SOUTH, delay=1), net=link_net)
                        m.set_block((xb, yb + 1, z_to), Block.solid(), net=link_net)
                        break
                    m.set_block((xb, yb - 1, zz), Block.glass())
                    if dist >= 10 and zz < z_to - 1:
                        m.set_block((xb, yb, zz), Block.repeater(Direction.SOUTH, delay=1), net=link_net)
                        dist = 0
                    else:
                        m.set_block((xb, yb, zz), Block.dust(), net=link_net)
                        dist += 1
        m.add_bus(out_name, list(insts[-1].bus(out_name).positions), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)

    return m


__all__ = [
    "place_z_glitchfree_1wide_lane",
    "place_z_torch_lane",
    "tile_blades_z",
]
