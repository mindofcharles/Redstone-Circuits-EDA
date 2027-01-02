"""Unit tests for core coordinate, direction, and block definitions."""

import unittest

from rsceda.sim.types import (
    HORIZONTAL_DIRECTIONS,
    Block,
    BlockType,
    ComparatorMode,
    Direction,
    Vec3,
)


class TestTypes(unittest.TestCase):
    def test_direction_rotations_and_mirrors(self) -> None:
        self.assertEqual(Direction.NORTH.rotate_cw(1), Direction.EAST)
        self.assertEqual(Direction.EAST.rotate_cw(1), Direction.SOUTH)
        self.assertEqual(Direction.SOUTH.rotate_cw(1), Direction.WEST)
        self.assertEqual(Direction.WEST.rotate_cw(1), Direction.NORTH)
        self.assertEqual(Direction.NORTH.left, Direction.WEST)
        self.assertEqual(Direction.NORTH.right, Direction.EAST)
        self.assertEqual(Direction.UP.rotate_cw(1), Direction.UP)
        self.assertEqual(Direction.DOWN.rotate_ccw(1), Direction.DOWN)

        self.assertEqual(Direction.EAST.mirror_x(), Direction.WEST)
        self.assertEqual(Direction.NORTH.mirror_x(), Direction.NORTH)
        self.assertEqual(Direction.NORTH.mirror_z(), Direction.SOUTH)
        self.assertEqual(Direction.EAST.mirror_z(), Direction.EAST)

    def test_vec3_transform_matches_direction_transform(self) -> None:
        base = Vec3(3, 2, -5)
        origin = Vec3(10, -4, 7)
        for rot in range(4):
            for mx in (False, True):
                for mz in (False, True):
                    for d in HORIZONTAL_DIRECTIONS:
                        p0 = base.transform(rot_cw=rot, mirror_x=mx, mirror_z=mz, origin=origin)
                        p1 = base.offset(d).transform(
                            rot_cw=rot, mirror_x=mx, mirror_z=mz, origin=origin
                        )
                        dt = d
                        if mx:
                            dt = dt.mirror_x()
                        if mz:
                            dt = dt.mirror_z()
                        dt = dt.rotate_cw(rot)
                        self.assertEqual(p0.offset(dt), p1)

    def test_block_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            Block(kind=BlockType.REPEATER, facing=Direction.UP)
        with self.assertRaises(ValueError):
            Block.repeater(Direction.NORTH, delay=0)
        with self.assertRaises(ValueError):
            Block.repeater(Direction.NORTH, delay=5)
        with self.assertRaises(ValueError):
            Block.torch(Direction.UP)
        with self.assertRaises(ValueError):
            Block.signal_source(16)
        with self.assertRaises(ValueError):
            Block.signal_source(-1)
        with self.assertRaises(ValueError):
            Block.button(Direction.DOWN, pulse_gt=1)

    def test_block_transformed(self) -> None:
        rep = Block.repeater(Direction.EAST, delay=3)
        rep_rot = rep.transformed(rot_cw=1)
        self.assertEqual(rep_rot.facing, Direction.SOUTH)
        self.assertEqual(rep_rot.delay, 3)

        rep_mx = rep.transformed(mirror_x=True)
        self.assertEqual(rep_mx.facing, Direction.WEST)

        comp = Block.comparator(Direction.NORTH, mode=ComparatorMode.SUBTRACT)
        comp_mz = comp.transformed(mirror_z=True)
        self.assertEqual(comp_mz.facing, Direction.SOUTH)
        self.assertEqual(comp_mz.mode, ComparatorMode.SUBTRACT)

        wt = Block.torch(Direction.WEST)
        self.assertEqual(wt.transformed(rot_cw=2).attached, Direction.EAST)
        ft = Block.torch(Direction.DOWN)
        self.assertEqual(ft.transformed(rot_cw=1, mirror_x=True).attached, Direction.DOWN)


if __name__ == "__main__":
    unittest.main()
