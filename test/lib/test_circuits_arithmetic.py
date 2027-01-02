"""Unit tests for crossbar interconnect and multi-floor ``BackplaneRouter``."""

import unittest

from circuits.lib.common import build_crossbar
from rsceda.hdl.backplane import BackplaneRouter
from rsceda.hdl.harness import CircuitHarness
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Direction, Vec3


class TestInterconnectAndBackplane(unittest.TestCase):
    def test_crossbar_permutation_and_fanout(self) -> None:
        m = Module("cb_test")
        # 4 inputs at z=0,2,4,6 -> reverse + fanout bit 0 to two outputs.
        routes = [
            (0, 6, "n0"),
            (0, 8, "n0"),
            (2, 4, "n1"),
            (4, 2, "n2"),
            (6, 0, "n3"),
        ]
        cb = build_crossbar(m, x_in=0, y_base=1, routes=routes)
        m.add_bus(
            "in",
            [Vec3(0, 1, z) for z in (0, 2, 4, 6)],
            PortDirection.INPUT,
            signal_dir=Direction.EAST,
        )
        m.add_bus(
            "out",
            [cb.dst_positions[z] for z in (0, 2, 4, 6, 8)],
            PortDirection.OUTPUT,
            signal_dir=Direction.EAST,
        )
        tb = CircuitHarness.for_module(m, verify_crosstalk=True)
        for v in range(16):
            b0 = (v >> 0) & 1
            b1 = (v >> 1) & 1
            b2 = (v >> 2) & 1
            b3 = (v >> 3) & 1
            expected = b3 | (b2 << 1) | (b1 << 2) | (b0 << 3) | (b0 << 4)
            tb.verify_vectors([({"in": v}, {"out": expected})])

    def test_backplane_router_bidirectional_fanout(self) -> None:
        m = Module("bp_unit_test")
        bp = BackplaneRouter(m, z_south_edge=0)
        in_pos = []
        out_pos = []
        for i in range(6):
            sx = bp.alloc_x_near(i * 15)
            d1 = bp.alloc_x_near(90 - i * 11)
            d2 = bp.alloc_x_near(i * 15 + 3)
            d3 = bp.alloc_x_near(i * 15 - 3)
            net = bp.add_net(f"n{i}", src_x=sx, dst_xs=[d1, d2, d3])
            in_pos.append(net.src_entry)
            out_pos.extend(net.dst_exits)
        m.add_bus("inp", in_pos, PortDirection.INPUT, signal_dir=Direction.NORTH)
        m.add_bus("out", out_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)

        tb = CircuitHarness.for_module(m, verify_crosstalk=True)
        vectors = []
        for val in (0x00, 0x3F, 0x15, 0x2A, 0x01, 0x20):
            exp = 0
            for i in range(6):
                if (val >> i) & 1:
                    exp |= 0b111 << (3 * i)
            vectors.append(({"inp": val}, {"out": exp}))
        tb.verify_vectors(vectors, max_gt=500)

    def test_backplane_router_multifloor_packed_col_clearance_2(self) -> None:
        m = Module("bp_multifloor_test")
        bp = BackplaneRouter(
            m,
            z_south_edge=0,
            z_north_edge=-30,
            col_clearance=2,
            track_floors=4,
            pack_tracks=True,
        )
        specs = []
        for i in range(10):
            sx = bp.reserve_x(i * 4)
            d1 = bp.reserve_x(42 + i * 4)
            d2 = bp.reserve_x(2 + i * 4)
            specs.append(
                (
                    f"n{i}",
                    sx,
                    [d1, d2],
                    "south" if i % 2 == 0 else "north",
                    ["south", "north"],
                    i == 0,
                )
            )
        nets = bp.route_packed(specs)
        self.assertEqual(bp.y_dst, 20)
        self.assertLessEqual(bp.num_groups, 3)

        for i in range(10):
            net = nets[f"n{i}"]
            m.add_port(
                f"in_{i}",
                net.src_entry,
                PortDirection.INPUT,
                signal_dir=Direction.NORTH if i % 2 == 0 else Direction.SOUTH,
            )
            m.add_port(
                f"out_s_{i}",
                net.dst_exits[0],
                PortDirection.OUTPUT,
                signal_dir=Direction.SOUTH,
            )
            m.add_port(
                f"out_n_{i}",
                net.dst_exits[1],
                PortDirection.OUTPUT,
                signal_dir=Direction.NORTH,
            )

        tb = CircuitHarness.for_module(m, verify_crosstalk=True)
        for pattern in (0x000, 0x3FF, 0x2AA, 0x155, 0x1E3):
            for i in range(10):
                tb.write(f"in_{i}", (pattern >> i) & 1)
            tb.run_until_stable(800)
            for i in range(10):
                exp = (pattern >> i) & 1
                self.assertEqual(tb.read(f"out_s_{i}"), exp)
                self.assertEqual(tb.read(f"out_n_{i}"), exp)


if __name__ == "__main__":
    unittest.main()
