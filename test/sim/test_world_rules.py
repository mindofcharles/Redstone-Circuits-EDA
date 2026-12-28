"""Unit tests for three-dimensional world placement, wire shapes, and power rules."""

import unittest

from rsceda.sim.simulator import Simulator
from rsceda.sim.types import Block, Direction, Vec3, WireSide
from rsceda.sim.world import PlacementError, World


class TestWorldRules(unittest.TestCase):
    def _make_floor(self, world: World, x0: int, x1: int, z0: int, z1: int, y: int = 0) -> None:
        for x in range(x0, x1 + 1):
            for z in range(z0, z1 + 1):
                world.set_block((x, y, z), Block.solid())

    def test_placement_validation(self) -> None:
        # Dust floating in air is invalid.
        w = World()
        w.set_block((0, 1, 0), Block.dust())
        with self.assertRaises(PlacementError):
            w.validate()

        # Dust on glass is valid.
        w.set_block((0, 0, 0), Block.glass())
        w.validate()

        # Wall torch attached to glass is invalid; attached to solid is valid.
        w2 = World()
        w2.set_block((0, 1, 0), Block.glass())
        w2.set_block((1, 1, 0), Block.torch(Direction.WEST))
        with self.assertRaises(PlacementError):
            w2.validate()

        w2.set_block((0, 1, 0), Block.solid())
        w2.validate()

        # Lever attached to air is invalid.
        w3 = World()
        w3.set_block((0, 1, 0), Block.lever(Direction.DOWN))
        with self.assertRaises(PlacementError):
            w3.validate()

    def test_dust_connectivity_116_rules(self) -> None:
        w = World()
        self._make_floor(w, -2, 6, -2, 4)

        # Isolated cross dust connects on all four horizontal sides.
        w.set_block((0, 1, 0), Block.dust(dot=False))
        conns = w.compute_dust_connections(Vec3(0, 1, 0))
        self.assertEqual(
            conns,
            {
                Direction.NORTH: WireSide.SIDE,
                Direction.EAST: WireSide.SIDE,
                Direction.SOUTH: WireSide.SIDE,
                Direction.WEST: WireSide.SIDE,
            },
        )

        # Isolated dot dust connects on zero horizontal sides.
        w.set_block((3, 1, 0), Block.dust(dot=True))
        self.assertEqual(
            w.compute_dust_connections(Vec3(3, 1, 0)),
            {
                Direction.NORTH: WireSide.NONE,
                Direction.EAST: WireSide.NONE,
                Direction.SOUTH: WireSide.NONE,
                Direction.WEST: WireSide.NONE,
            },
        )

        # Single-sided connection extends to opposite side only (line).
        w2 = World()
        self._make_floor(w2, 0, 4, 0, 4)
        w2.set_block((1, 1, 1), Block.dust())
        w2.set_block((2, 1, 1), Block.dust())
        c1 = w2.compute_dust_connections(Vec3(1, 1, 1))
        self.assertEqual(c1[Direction.EAST], WireSide.SIDE)
        self.assertEqual(c1[Direction.WEST], WireSide.SIDE)
        self.assertEqual(c1[Direction.NORTH], WireSide.NONE)
        self.assertEqual(c1[Direction.SOUTH], WireSide.NONE)

        # L-bend does not point into the other two sides.
        w2.set_block((1, 1, 2), Block.dust())
        c_corner = w2.compute_dust_connections(Vec3(1, 1, 1))
        self.assertEqual(c_corner[Direction.EAST], WireSide.SIDE)
        self.assertEqual(c_corner[Direction.SOUTH], WireSide.SIDE)
        self.assertEqual(c_corner[Direction.NORTH], WireSide.NONE)
        self.assertEqual(c_corner[Direction.WEST], WireSide.NONE)

    def test_target_block_redirects_dust_and_conducts(self) -> None:
        w = World()
        self._make_floor(w, 0, 4, 0, 4)
        # Straight East-West dust line along z=1; target block at (2, 1, 2) redirects dust at (2, 1, 1).
        w.set_block((0, 1, 1), Block.lever(Direction.DOWN, powered=True))
        w.set_block((1, 1, 1), Block.dust())
        w.set_block((2, 1, 1), Block.dust())
        w.set_block((3, 1, 1), Block.dust())
        w.set_block((2, 1, 2), Block.target())
        w.set_block((2, 1, 3), Block.repeater(Direction.SOUTH, delay=1))

        conns = w.compute_dust_connections(Vec3(2, 1, 1))
        self.assertEqual(conns[Direction.SOUTH], WireSide.SIDE)

        sim = Simulator(w)
        sim.run_until_stable()
        self.assertTrue(sim.get_repeater_powered((2, 1, 3)))

        # Replace TARGET with plain SOLID: dust no longer redirects into (2, 1, 2).
        w.set_block((2, 1, 2), Block.solid())
        sim2 = Simulator(w)
        sim2.run_until_stable()
        self.assertFalse(sim2.get_repeater_powered((2, 1, 3)))

    def test_strong_vs_weak_power_through_solid_block(self) -> None:
        # Weak power: lever -> dust -> solid -> (dust fails, repeater succeeds).
        w_weak = World()
        self._make_floor(w_weak, 0, 6, 0, 4)
        w_weak.set_block((0, 1, 1), Block.lever(Direction.DOWN, powered=True))
        w_weak.set_block((1, 1, 1), Block.dust())
        w_weak.set_block((2, 1, 1), Block.solid())  # Weakly powered by dust at (1, 1, 1)
        w_weak.set_block((3, 1, 1), Block.dust())   # Must NOT receive power
        w_weak.set_block((2, 1, 2), Block.repeater(Direction.SOUTH, delay=1))  # Must receive power

        sim_w = Simulator(w_weak)
        sim_w.run_until_stable()
        self.assertEqual(sim_w.get_dust_power((3, 1, 1)), 0)
        self.assertTrue(sim_w.get_repeater_powered((2, 1, 2)))

        # Strong power: lever -> repeater -> solid -> (both dust and repeater succeed).
        w_strong = World()
        self._make_floor(w_strong, 0, 6, 0, 4)
        w_strong.set_block((0, 1, 1), Block.lever(Direction.DOWN, powered=True))
        w_strong.set_block((1, 1, 1), Block.repeater(Direction.EAST, delay=1))
        w_strong.set_block((2, 1, 1), Block.solid())  # Strongly powered by repeater
        w_strong.set_block((3, 1, 1), Block.dust())
        w_strong.set_block((2, 1, 2), Block.repeater(Direction.SOUTH, delay=1))

        sim_s = Simulator(w_strong)
        sim_s.run_until_stable()
        self.assertEqual(sim_s.get_dust_power((3, 1, 1)), 15)
        self.assertTrue(sim_s.get_repeater_powered((2, 1, 2)))

    def test_redstone_block_does_not_power_adjacent_solid_block(self) -> None:
        w = World()
        self._make_floor(w, 0, 5, 0, 3)
        w.set_block((1, 1, 1), Block.redstone_block())
        w.set_block((2, 1, 1), Block.solid())
        w.set_block((3, 1, 1), Block.repeater(Direction.EAST, delay=1))
        w.set_block((2, 2, 1), Block.torch(Direction.DOWN))
        w.set_block((1, 1, 2), Block.dust())  # Directly adjacent to redstone block -> powered 15.

        sim = Simulator(w)
        sim.run_until_stable()
        self.assertEqual(sim.get_dust_power((1, 1, 2)), 15)
        self.assertFalse(sim.get_repeater_powered((3, 1, 1)))
        self.assertTrue(sim.get_torch_lit((2, 2, 1)))

    def test_glass_vertical_diode_and_solid_wire_cutting(self) -> None:
        # Glass staircase: signal travels UP, blocked going DOWN.
        w_up = World()
        w_up.set_block((0, 0, 0), Block.solid())
        w_up.set_block((0, 1, 0), Block.lever(Direction.DOWN, powered=True))
        w_up.set_block((1, 0, 0), Block.solid())
        w_up.set_block((1, 1, 0), Block.dust())
        w_up.set_block((2, 1, 0), Block.glass())
        w_up.set_block((2, 2, 0), Block.dust())
        w_up.set_block((3, 2, 0), Block.glass())
        w_up.set_block((3, 3, 0), Block.dust())

        sim_up = Simulator(w_up)
        self.assertEqual(sim_up.get_dust_power((1, 1, 0)), 15)
        self.assertEqual(sim_up.get_dust_power((2, 2, 0)), 14)
        self.assertEqual(sim_up.get_dust_power((3, 3, 0)), 13)

        # Reverse direction: power at top of glass staircase must NOT travel down.
        w_down = World()
        w_down.set_block((1, 0, 0), Block.solid())
        w_down.set_block((1, 1, 0), Block.dust())
        w_down.set_block((2, 1, 0), Block.glass())
        w_down.set_block((2, 2, 0), Block.dust())
        w_down.set_block((3, 1, 0), Block.solid())
        w_down.set_block((3, 2, 0), Block.lever(Direction.DOWN, powered=True))

        sim_down = Simulator(w_down)
        self.assertEqual(sim_down.get_dust_power((2, 2, 0)), 15)
        self.assertEqual(sim_down.get_dust_power((1, 1, 0)), 0)

        # Replace glass at (2, 1, 0) with solid: now downward propagation works!
        w_down.set_block((2, 1, 0), Block.solid())
        sim_solid_down = Simulator(w_down)
        self.assertEqual(sim_solid_down.get_dust_power((1, 1, 0)), 14)

        # Place a solid block directly above lower dust at (1, 2, 0): cuts signal!
        w_down.set_block((1, 2, 0), Block.solid())
        sim_cut = Simulator(w_down)
        self.assertEqual(sim_cut.get_dust_power((1, 1, 0)), 0)

        # Replace the cutting block with GLASS at (1, 2, 0): glass does NOT cut the wire!
        w_down.set_block((1, 2, 0), Block.glass())
        sim_uncut = Simulator(w_down)
        self.assertEqual(sim_uncut.get_dust_power((1, 1, 0)), 14)

    def test_signal_attenuation_exact_15_limit(self) -> None:
        w = World()
        self._make_floor(w, 0, 17, 0, 0)
        w.set_block((0, 1, 0), Block.lever(Direction.DOWN, powered=True))
        for x in range(1, 17):
            w.set_block((x, 1, 0), Block.dust())

        sim = Simulator(w)
        for x in range(1, 16):
            self.assertEqual(sim.get_dust_power((x, 1, 0)), 16 - x)
        self.assertEqual(sim.get_dust_power((16, 1, 0)), 0)


if __name__ == "__main__":
    unittest.main()
