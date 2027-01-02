"""Unit tests for the Java Edition 1.21.1 NBT codec and Anvil (.mca) exporter."""

from __future__ import annotations

import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from circuits.lib.arithmetic import build_dense_alu
from rsceda.export.anvil import (
    MC_DATA_VERSION,
    MC_VERSION_NAME,
    export_world_to_anvil,
    wrap_module_for_minecraft,
)
from rsceda.export.nbt import (
    TAG_COMPOUND,
    TAG_END,
    TAG_STRING,
    NbtByte,
    NbtByteArray,
    NbtCompound,
    NbtDouble,
    NbtFloat,
    NbtInt,
    NbtIntArray,
    NbtList,
    NbtLong,
    NbtLongArray,
    NbtShort,
    NbtString,
    decode_nbt,
    decode_nbt_gzip,
    encode_nbt,
    encode_nbt_gzip,
)
from rsceda.sim.simulator import Simulator
from rsceda.sim.types import Block, ComparatorMode, Direction
from rsceda.sim.world import World


def _read_chunk_from_mca(save_dir: Path, cx: int, cz: int) -> NbtCompound:
    rx = cx >> 5
    rz = cz >> 5
    mca_path = save_dir / "region" / f"r.{rx}.{rz}.mca"
    raw = mca_path.read_bytes()
    slot = (cx & 31) + ((cz & 31) << 5)
    loc = struct.unpack_from(">I", raw, slot * 4)[0]
    sector_offset = loc >> 8
    sector_count = loc & 0xFF
    if sector_offset < 2 or sector_count == 0:
        raise KeyError(f"Chunk ({cx}, {cz}) not present in {mca_path}")
    off = sector_offset * 4096
    length, comp_type = struct.unpack_from(">IB", raw, off)
    if comp_type != 2:
        raise AssertionError(f"Expected zlib compression type 2, got {comp_type}")
    payload = raw[off + 5 : off + 4 + length]
    _, root = decode_nbt(zlib.decompress(payload))
    return root


def _read_block_from_chunk(
    chunk: NbtCompound, x: int, y: int, z: int
) -> tuple[str, dict[str, str]]:
    sy = y >> 4
    lx, ly, lz = x & 15, y & 15, z & 15
    block_idx = (ly << 8) | (lz << 4) | lx

    for sec in chunk.entries["sections"].items:
        if sec.entries["Y"].value != sy:
            continue
        bs = sec.entries["block_states"]
        palette = bs.entries["palette"].items
        if len(palette) == 1:
            entry = palette[0]
        else:
            bits = max(4, (len(palette) - 1).bit_length())
            per_long = 64 // bits
            long_idx = block_idx // per_long
            bit_idx = (block_idx % per_long) * bits
            raw_long = bs.entries["data"].value[long_idx]
            u64 = raw_long & ((1 << 64) - 1)
            pid = (u64 >> bit_idx) & ((1 << bits) - 1)
            entry = palette[pid]
        name = entry.entries["Name"].value
        props: dict[str, str] = {}
        if "Properties" in entry.entries:
            props = {
                k: v.value for k, v in entry.entries["Properties"].entries.items()
            }
        return name, props
    return "minecraft:air", {}


class TestNbtCodec(unittest.TestCase):
    def test_roundtrip_all_tag_types(self) -> None:
        doc = NbtCompound(
            {
                "b": NbtByte(-42),
                "s": NbtShort(-12345),
                "i": NbtInt(MC_DATA_VERSION),
                "l": NbtLong(-(1 << 60)),
                "f": NbtFloat(1.5),
                "d": NbtDouble(-3.25),
                "ba": NbtByteArray(b"\x00\x7f\x80\xff"),
                "str": NbtString("minecraft:redstone_wire"),
                "list_str": NbtList(TAG_STRING, [NbtString("a"), NbtString("b")]),
                "list_empty": NbtList(TAG_END, []),
                "ia": NbtIntArray([-1, 0, 123456]),
                "la": NbtLongArray([-(1 << 62), 0, (1 << 62) - 1]),
                "nested": NbtCompound({"ok": NbtByte(1)}),
            }
        )
        raw = encode_nbt(doc, root_name="root")
        name, parsed = decode_nbt(raw)
        self.assertEqual(name, "root")
        self.assertEqual(parsed, doc)

        gz = encode_nbt_gzip(doc)
        _, parsed_gz = decode_nbt_gzip(gz)
        self.assertEqual(parsed_gz, doc)


class TestAnvilExporter1211(unittest.TestCase):
    def test_block_states_facing_flips_and_block_entities(self) -> None:
        """Verify exact Minecraft 1.21.1 block states, facing flips, and block entities."""
        w = World()
        for x in range(10):
            for z in range(4):
                w.set_block((x, 0, z), Block.solid())

        # Lever -> Dust -> Repeater(EAST, delay=3) -> Solid -> Wall Torch(attached WEST) -> Lamp
        w.set_block((0, 1, 1), Block.lever(Direction.DOWN, powered=True))
        w.set_block((1, 1, 1), Block.dust())
        w.set_block((2, 1, 1), Block.repeater(Direction.EAST, delay=3))
        w.set_block((3, 1, 1), Block.solid())
        w.set_block((4, 1, 1), Block.torch(Direction.WEST))
        w.set_block((5, 1, 1), Block.lamp())

        # SignalSource(level=10) -> Comparator(SOUTH, SUBTRACT) -> Target
        w.set_block((7, 1, 0), Block.signal_source(10))
        w.set_block((7, 1, 1), Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT))
        w.set_block((7, 1, 2), Block.target())

        # Glass + floor torch + button
        w.set_block((8, 1, 1), Block.glass())
        w.set_block((8, 2, 1), Block.torch(Direction.DOWN))
        w.set_block((0, 1, 3), Block.button(Direction.DOWN, pulse_gt=20))

        sim = Simulator(w)
        sim.run_until_stable()

        with tempfile.TemporaryDirectory() as td:
            save_dir = Path(td) / "TestSave"
            stats = export_world_to_anvil(
                w,
                save_dir,
                level_name="Test 1.21.1",
                y_offset=64,
                simulator=sim,
                full_bright=True,
                add_viewing_platform=True,
            )
            self.assertEqual(stats.data_version, MC_DATA_VERSION)
            self.assertEqual(stats.block_entities_written, 2)  # 1 comparator + 1 barrel

            # Verify level.dat metadata for Minecraft Java 1.21.1
            _, level_root = decode_nbt_gzip((save_dir / "level.dat").read_bytes())
            data = level_root.entries["Data"]
            self.assertEqual(data.entries["DataVersion"].value, 3955)
            self.assertEqual(data.entries["Version"].entries["Name"].value, MC_VERSION_NAME)
            self.assertEqual(data.entries["GameType"].value, 1)
            self.assertEqual(
                data.entries["WorldGenSettings"]
                .entries["dimensions"]
                .entries["minecraft:overworld"]
                .entries["generator"]
                .entries["settings"]
                .entries["biome"]
                .value,
                "minecraft:the_void",
            )

            # Verify exact chunk contents at chunk (0, 0)
            chunk = _read_chunk_from_mca(save_dir, 0, 0)
            self.assertEqual(chunk.entries["DataVersion"].value, 3955)
            self.assertEqual(chunk.entries["Status"].value, "minecraft:full")
            self.assertEqual(chunk.entries["isLightOn"].value, 1)

            # Repeater signal flows EAST -> Minecraft NBT facing must be "west"!
            name, props = _read_block_from_chunk(chunk, 2, 65, 1)
            self.assertEqual(name, "minecraft:repeater")
            self.assertEqual(props["facing"], "west")
            self.assertEqual(props["delay"], "3")
            self.assertEqual(props["powered"], "true")
            self.assertEqual(props["locked"], "false")

            # Wall torch attached to WEST block points EAST -> facing="east", lit="false" (powered host!)
            name, props = _read_block_from_chunk(chunk, 4, 65, 1)
            self.assertEqual(name, "minecraft:redstone_wall_torch")
            self.assertEqual(props["facing"], "east")
            self.assertEqual(props["lit"], "false")

            # Comparator signal flows SOUTH -> Minecraft NBT facing must be "north"!
            name, props = _read_block_from_chunk(chunk, 7, 65, 1)
            self.assertEqual(name, "minecraft:comparator")
            self.assertEqual(props["facing"], "north")
            self.assertEqual(props["mode"], "subtract")
            self.assertEqual(props["powered"], "true")

            # Floor torch on glass -> minecraft:redstone_torch[lit=true]
            name, props = _read_block_from_chunk(chunk, 8, 66, 1)
            self.assertEqual(name, "minecraft:redstone_torch")
            self.assertEqual(props["lit"], "true")

            # Redstone wire power=15 and connected horizontally
            name, props = _read_block_from_chunk(chunk, 1, 65, 1)
            self.assertEqual(name, "minecraft:redstone_wire")
            self.assertEqual(props["power"], "15")
            self.assertEqual(props["west"], "side")
            self.assertEqual(props["east"], "side")

            # SignalSource -> minecraft:barrel[facing=up,open=false]
            name, props = _read_block_from_chunk(chunk, 7, 65, 0)
            self.assertEqual(name, "minecraft:barrel")
            self.assertEqual(props["facing"], "up")
            self.assertEqual(props["open"], "false")

            # Block entities: comparator OutputSignal=10 and barrel with 18 shovels (level 10)
            bes = {be.entries["id"].value: be for be in chunk.entries["block_entities"].items}
            self.assertEqual(bes["minecraft:comparator"].entries["OutputSignal"].value, 10)
            barrel_items = bes["minecraft:barrel"].entries["Items"].items
            self.assertEqual(len(barrel_items), 18)
            self.assertEqual(barrel_items[0].entries["count"].value, 1)
            self.assertEqual(barrel_items[0].entries["id"].value, "minecraft:wooden_shovel")

        sim.close()

    def test_dense_alu8_live_settled_export_and_module_coloring(self) -> None:
        """Export wrapped live-settled dense ALU(8) and verify palette packing & module colors."""
        mod = wrap_module_for_minecraft(
            build_dense_alu(8), attach_input_levers=True, attach_output_lamps=True
        )
        world = mod.to_world(validate=True)
        sim = Simulator(world, validate=False)
        sim.run_until_stable()
        # Drive ADD(5, 3) = 8 on the levers before exporting.
        for i, pos in enumerate(mod.buses["a"].positions):
            sim.set_lever(pos, bool((5 >> i) & 1))
        for i, pos in enumerate(mod.buses["b"].positions):
            sim.set_lever(pos, bool((3 >> i) & 1))
        sim.run_until_stable()

        with tempfile.TemporaryDirectory() as td:
            save_dir = Path(td) / "ALU8"
            stats = export_world_to_anvil(
                mod,
                save_dir,
                level_name="Dense ALU8 Live Test",
                y_offset=64,
                simulator=sim,
                color_by_module=True,
                full_bright=True,
            )
            self.assertGreater(stats.blocks_exported, 3_000)
            self.assertGreater(stats.chunks_written, 4)
            self.assertTrue((save_dir / "level.dat").is_file())

            # Verify output lamp for result[3] (bit 3 = 1 for 5+3=8) is lit in the .mca file.
            res_bus = mod.buses["result"]
            r3 = res_bus.positions[3]
            lamp3 = r3.offset(res_bus.bit_signal_dir(3), 2)
            chunk = _read_chunk_from_mca(save_dir, lamp3.x >> 4, lamp3.z >> 4)
            name, props = _read_block_from_chunk(chunk, lamp3.x, lamp3.y + 64, lamp3.z)
            self.assertEqual(name, "minecraft:redstone_lamp")
            self.assertEqual(props["lit"], "true")

            # Verify result[0] lamp (bit 0 = 0 for 8) is unlit.
            r0 = res_bus.positions[0]
            lamp0 = r0.offset(res_bus.bit_signal_dir(0), 2)
            chunk0 = _read_chunk_from_mca(save_dir, lamp0.x >> 4, lamp0.z >> 4)
            name0, props0 = _read_block_from_chunk(chunk0, lamp0.x, lamp0.y + 64, lamp0.z)
            self.assertEqual(name0, "minecraft:redstone_lamp")
            self.assertEqual(props0["lit"], "false")

        sim.close()


if __name__ == "__main__":
    unittest.main()
