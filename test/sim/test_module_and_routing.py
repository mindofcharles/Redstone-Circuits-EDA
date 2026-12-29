"""Unit tests for Module hierarchy, collision/crosstalk checks, routing, and harness tools."""

import unittest

from rsceda.hdl.harness import CircuitHarness, WaveformRecorder, render_layer_ascii
from rsceda.hdl.module import (
    CollisionError,
    CrosstalkError,
    Module,
    PortDirection,
    check_crosstalk,
)
from rsceda.hdl.routing import (
    place_glass_ladder,
    place_staircase,
    place_torch_tower,
    route_bus,
    route_manhattan,
    route_straight,
)
from rsceda.sim.simulator import Simulator
from rsceda.sim.types import Block, Direction, Vec3


def _build_not_module() -> Module:
    """Build a small reusable 3D NOT gate module (input at (0,1,0), output dust at (3,1,0))."""
    m = Module("not_gate")
    m.fill((0, 0, 0), (3, 0, 0), Block.solid())
    m.set_block((0, 1, 0), Block.dust(), net="in")
    m.set_block((1, 1, 0), Block.solid(), net="in")
    m.set_block((2, 1, 0), Block.torch(Direction.WEST), net="out")
    m.set_block((3, 1, 0), Block.dust(), net="out")
    m.add_port("in", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("out", (3, 1, 0), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def _build_nor_module() -> Module:
    """Build a 2-input NOR gate module (inputs at (0,1,0) & (0,1,2), output at (5,1,1))."""
    m = Module("nor_gate")
    m.fill((0, 0, 0), (5, 0, 2), Block.solid())
    m.set_block((0, 1, 0), Block.dust(), net="in_wire")
    m.set_block((0, 1, 2), Block.dust(), net="in_wire")
    m.set_block((1, 1, 0), Block.dust(), net="in_wire")
    m.set_block((1, 1, 1), Block.dust(), net="in_wire")
    m.set_block((1, 1, 2), Block.dust(), net="in_wire")
    m.set_block((2, 1, 1), Block.dust(), net="in_wire")
    m.set_block((3, 1, 1), Block.solid(), net="in_wire")
    m.set_block((4, 1, 1), Block.torch(Direction.WEST), net="out")
    m.set_block((5, 1, 1), Block.dust(), net="out")
    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", (0, 1, 2), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("out", (5, 1, 1), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


class TestModulesAndRouting(unittest.TestCase):
    def test_module_rotation_and_mirroring_preserves_logic(self) -> None:
        not_gate = _build_not_module()
        for rot in range(4):
            for mirror_x in (False, True):
                top = Module(f"top_r{rot}_mx{int(mirror_x)}")
                inst = top.place(
                    not_gate, at=(5, 0, 5), rot_cw=rot, mirror_x=mirror_x, name="u0"
                )
                in_port = inst.port("in")
                out_port = inst.port("out")
                assert in_port.signal_dir is not None

                # Attach an input lever behind the rotated/mirrored input port.
                lever_pos = in_port.pos.offset(in_port.signal_dir.opposite)
                top.set_block(lever_pos.down(), Block.solid(), allow_shared_solid=True)
                top.set_block(lever_pos, Block.lever(Direction.DOWN, powered=False))
                top.add_port("in", lever_pos, PortDirection.INPUT)
                top.add_port("out", out_port.pos, PortDirection.OUTPUT)

                harness = CircuitHarness(top)
                harness.verify_vectors(
                    [
                        ({"in": 0}, {"out": 1}),
                        ({"in": 1}, {"out": 0}),
                        ({"in": 0}, {"out": 1}),
                    ]
                )

    def test_collision_detection_and_shared_solid(self) -> None:
        m = Module("collide")
        m.set_block((0, 0, 0), Block.solid())
        with self.assertRaises(CollisionError):
            m.set_block((0, 0, 0), Block.glass())

        # Shared solid allowed when opted in.
        m.set_block((0, 0, 0), Block.solid(), allow_shared_solid=True)

        # Submodule collision raises CollisionError without mutating parent.
        sub = Module("sub")
        sub.set_block((0, 0, 0), Block.glass())
        sub.set_block((1, 0, 0), Block.solid())
        with self.assertRaises(CollisionError):
            m.place(sub, at=(0, 0, 0), name="s0")
        self.assertEqual(m.get_block((1, 0, 0)), Block.air())

    def test_crosstalk_detection(self) -> None:
        # Two adjacent parallel wires on different nets must trigger CrosstalkError.
        bad = Module("bad_bus")
        bad.fill((0, 0, 0), (3, 0, 1), Block.solid())
        for x in range(4):
            bad.set_block((x, 1, 0), Block.dust(), net="bit0")
            bad.set_block((x, 1, 1), Block.dust(), net="bit1")

        with self.assertRaises(CrosstalkError):
            bad.to_world(verify_crosstalk=True)

        # Separating by 1 air column eliminates crosstalk.
        good = Module("good_bus")
        good.fill((0, 0, 0), (3, 0, 2), Block.solid())
        for x in range(4):
            good.set_block((x, 1, 0), Block.dust(), net="bit0")
            good.set_block((x, 1, 2), Block.dust(), net="bit1")

        w = good.to_world(verify_crosstalk=True)
        self.assertEqual(check_crosstalk(w), [])

    def test_routing_long_line_manhattan_bus_and_vertical(self) -> None:
        m = Module("route_test")
        # 1. Long 32-block line with automatic repeaters.
        m.set_block((0, 0, 0), Block.solid())
        m.set_block((0, 1, 0), Block.lever(Direction.DOWN, powered=True), net="long")
        res = route_straight(m, (1, 1, 0), Direction.EAST, 32, net="long")
        self.assertGreaterEqual(res.repeaters_placed, 2)

        # 2. Manhattan route with corner and repeater refresh.
        m.set_block((0, 0, 4), Block.solid())
        m.set_block((0, 1, 4), Block.lever(Direction.DOWN, powered=True), net="manh")
        res_m = route_manhattan(m, (1, 1, 4), (16, 1, 12), order="xz", net="manh")

        # 3. 4-bit spaced bus with automatic spacing validation.
        with self.assertRaises(ValueError):
            route_bus(m, [(0, 1, 20), (0, 1, 21)], Direction.EAST, 5)

        starts = [(1, 1, 20 + i * 2) for i in range(4)]
        for idx, p in enumerate(starts):
            m.set_block((0, 0, p[2]), Block.solid())
            m.set_block((0, 1, p[2]), Block.lever(Direction.DOWN, powered=(idx % 2 == 1)), net=f"b[{idx}]")
        bus_res = route_bus(m, starts, Direction.EAST, 18, net_prefix="b")

        # 4. Torch tower (2 stages preserves polarity) + glass ladder (zero delay upward).
        m.set_block((0, 0, 32), Block.solid())
        m.set_block((0, 1, 32), Block.lever(Direction.DOWN, powered=True), net="tower")
        m.set_block((1, 0, 32), Block.solid())
        m.set_block((1, 1, 32), Block.dust(), net="tower")
        top_solid = place_torch_tower(m, (2, 1, 32), stages=2, net="tower")
        m.set_block(top_solid.up(), Block.dust(), net="tower")

        m.set_block((0, 0, 36), Block.solid())
        m.set_block((0, 1, 36), Block.lever(Direction.DOWN, powered=True), net="ladder")
        ladder_top = place_glass_ladder(m, (1, 1, 36), Direction.EAST, steps=6, net="ladder")

        # 5. Downward solid staircase.
        m.set_block((0, 5, 40), Block.solid())
        m.set_block((0, 6, 40), Block.lever(Direction.DOWN, powered=True), net="stairs")
        m.set_block((1, 5, 40), Block.solid())
        m.set_block((1, 6, 40), Block.dust(), net="stairs")
        stair_end = place_staircase(m, (1, 6, 40), Direction.EAST, delta_y=-4, net="stairs")

        world = m.to_world(validate=True, verify_crosstalk=True)
        sim = Simulator(world)
        sim.run_until_stable()

        self.assertGreater(sim.get_dust_power(res.end), 0)
        self.assertGreater(sim.get_dust_power(res_m.end), 0)
        for idx, r in enumerate(bus_res):
            expected_on = idx % 2 == 1
            self.assertEqual(sim.get_dust_power(r.end) > 0, expected_on)
        self.assertEqual(sim.get_dust_power(top_solid.up()), 15)
        self.assertEqual(sim.get_dust_power(ladder_top), 9)  # 15 - 6 steps
        self.assertEqual(sim.get_dust_power(stair_end.end), 11)  # 15 - 4 steps

    def test_harness_bus_waveform_and_ascii_render(self) -> None:
        # Compose two NOR gates into an OR gate (NOR followed by NOT) and verify via CircuitHarness.
        nor_mod = _build_nor_module()
        not_mod = _build_not_module()

        top = Module("or_via_modules")
        u_nor = top.place(nor_mod, at=(1, 0, 0), name="u_nor")
        u_not = top.place(not_mod, at=(7, 0, 1), name="u_not")
        # Connect u_nor.out (6,1,1) to u_not.in (7,1,1) — they are directly adjacent.
        top.allow_net_coupling("u_nor.out", "u_not.in")

        # Add input levers at (0,1,0) and (0,1,2) and register as a 2-bit bus "in".
        for z in (0, 2):
            top.set_block((0, 0, z), Block.solid())
            top.set_block((0, 1, z), Block.lever(Direction.DOWN, powered=False))
        top.add_bus("in", [(0, 1, 0), (0, 1, 2)], PortDirection.INPUT)
        top.add_port("out", u_not.port_pos("out"), PortDirection.OUTPUT)

        harness = CircuitHarness(top, verify_crosstalk=True)
        harness.verify_vectors(
            [
                ({"in": 0b00}, {"out": 0}),
                ({"in": 0b01}, {"out": 1}),
                ({"in": 0b10}, {"out": 1}),
                ({"in": 0b11}, {"out": 1}),
                ({"in": 0b00}, {"out": 0}),
            ]
        )

        # Verify WaveformRecorder and ASCII slicer produce clean structured output.
        rec = WaveformRecorder(harness.sim)
        rec.add_harness_port(harness, "in")
        rec.add_harness_port(harness, "out")
        rec.sample()
        harness.write("in", 0b01)
        rec.step_and_sample_gt(6)
        wf = rec.render_ascii()
        self.assertIn("in |", wf)
        self.assertIn("out |", wf)

        ascii_map = render_layer_ascii(harness.sim, y=1)
        self.assertIn("Layer y=1", ascii_map)
        self.assertIn("V1", ascii_map)
        self.assertIn("T*", ascii_map)

    def test_stacked_returns_and_dual_sided_north_floorplan(self) -> None:
        from rsceda.hdl.backplane import BackplaneRouter
        from rsceda.hdl.floorplan import (
            OverpassJogAllocator,
            drop_north_input,
            drop_south_input,
            place_in_north_slot,
            place_in_slot,
            route_stacked_north_return,
            route_stacked_return,
        )

        # Build a tiny 8-bit pass-through buffer macro (rot_cw=0: in South -> out South).
        def _buf8() -> Module:
            sub = Module("buf8")
            in_ps: list[Vec3] = []
            out_ps: list[Vec3] = []
            for i in range(8):
                x = i * 4
                for z in range(4):
                    sub.set_block((x, 0, z), Block.solid(), allow_shared_solid=True)
                sub.set_block((x, 1, 0), Block.repeater(Direction.SOUTH, delay=1), net=f"b{i}")
                sub.set_block((x, 1, 1), Block.dust(), net=f"b{i}")
                sub.set_block((x, 1, 2), Block.repeater(Direction.SOUTH, delay=1), net=f"b{i}")
                sub.set_block((x, 1, 3), Block.dust(), net=f"b{i}")
                in_ps.append(Vec3(x, 1, 0))
                out_ps.append(Vec3(x, 1, 3))
            sub.add_bus("d", in_ps, PortDirection.INPUT, signal_dir=Direction.SOUTH)
            sub.add_bus("q", out_ps, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
            return sub

        buf = _buf8()
        m = Module("dual_sided_floorplan_test")
        z_north = -84
        bp = BackplaneRouter(
            m,
            z_south_edge=0,
            z_north_edge=z_north,
            y_base=0,
            col_clearance=2,
            track_floors=2,
        )
        y_bp = bp.y_dst  # 12

        # 1. South module at x = 20..48, z = 24..27; external inputs enter at z = 0!
        s_inst, _, s_hi = place_in_slot(m, buf, slot_x=20, target_min_z=24, name="south_buf")
        in_positions: list[Vec3] = []
        s_src_xs: dict[str, int] = {}
        for i in range(8):
            xs = bp.reserve_x(2 * i)
            in_positions.append(Vec3(xs, 0, 0))
            s_src_xs[f"in_{i}"] = xs

        s_dsts: dict[str, int] = {}
        for i, p in enumerate(s_inst.bus_positions("d")):
            xd = bp.reserve_x(p.x)
            s_dsts[f"in_{i}"] = xd
            drop_south_input(m, x_dst=xd, target=p, net=f"bp_in_{i}", target_net="", y_bp=y_bp)

        # Stacked 4-deck South return: 8 pins -> only 2 bands (4 blocks Z vs 16 planar!).
        s_ret = route_stacked_return(
            m,
            pins=[(p, f"mid_{i}", "") for i, p in enumerate(s_inst.bus_positions("q"))],
            z_turn_base=s_hi.z + 4,
            x_ret_start=s_hi.x + 4,
            bp=bp,
            pitch=2,
            num_decks=4,
        )

        # 2. North module placed directly OPPOSITE South module (slot_x=20, rot_cw=2 -> NORTH-facing!)
        # Deliberately collides on EVERY pin p.x with South module's d pins, exercising OverpassJogAllocator!
        n_inst, n_lo, _ = place_in_north_slot(
            m, buf, slot_x=20, target_max_z=z_north - 36, rot_cw=2, name="north_buf"
        )
        jog_alloc = OverpassJogAllocator(z_first=z_north - 4)
        n_dsts: dict[str, int] = {}
        for i, p in enumerate(n_inst.bus_positions("d")):
            if bp.is_x_available(p.x):
                xd = bp.reserve_x(p.x)
                zb = None
            else:
                xd = bp.alloc_x_near(p.x)
                zb = jog_alloc.alloc(xd, p.x)
            n_dsts[f"mid_{i}"] = xd
            drop_north_input(
                m,
                x_dst=xd,
                target=p,
                net=f"bp_mid_{i}",
                target_net="",
                z_bp=z_north,
                y_bp=y_bp,
                z_bend=zb,
            )

        # Stacked 4-deck North return back South to z_north, then route back to South outputs!
        n_ret, last_nx = route_stacked_north_return(
            m,
            pins=[(p, f"out_{i}", "") for i, p in enumerate(n_inst.bus_positions("q"))],
            z_turn_base=n_lo.z - 4,
            x_ret_start=s_hi.x + 4,
            bp=bp,
            z_bp=z_north,
            pitch=2,
            num_decks=4,
            use_free_x=True,
        )

        # Route all nets through dual-sided BackplaneRouter!
        out_positions: list[Vec3] = []
        for i in range(8):
            bp.add_net(f"in_{i}", src_x=s_src_xs[f"in_{i}"], dst_xs=[s_dsts[f"in_{i}"]], src_side="south", dst_sides=["south"])
            bp.add_net(f"mid_{i}", src_x=s_ret[f"mid_{i}"], dst_xs=[n_dsts[f"mid_{i}"]], src_side="south", dst_sides=["north"])
            xo = bp.alloc_x_east(max(last_nx, s_hi.x + 24) + 2 * i)
            bp.add_net(f"out_{i}", src_x=n_ret[f"out_{i}"], dst_xs=[xo], src_side="north", dst_sides=["south"])
            out_positions.append(Vec3(xo, y_bp, 0))

        m.add_bus("in", in_positions, PortDirection.INPUT, signal_dir=Direction.NORTH)
        m.add_bus("out", out_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)

        tb = CircuitHarness.for_module(m, verify_crosstalk=True)
        tb.verify_vectors(
            [
                ({"in": 0x00}, {"out": 0x00}),
                ({"in": 0xA5}, {"out": 0xA5}),
                ({"in": 0x5A}, {"out": 0x5A}),
                ({"in": 0xFF}, {"out": 0xFF}),
                ({"in": 0x3C}, {"out": 0x3C}),
            ],
            max_gt=1_000,
        )


if __name__ == "__main__":
    unittest.main()
