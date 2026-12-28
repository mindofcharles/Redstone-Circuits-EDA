"""Minecraft Java Edition 1.21.1 block-state, block-entity, and section NBT builders."""

from __future__ import annotations

from typing import Any

from rsceda.export.nbt import (
    TAG_COMPOUND,
    TAG_STRING,
    NbtByte,
    NbtByteArray,
    NbtCompound,
    NbtInt,
    NbtList,
    NbtLongArray,
    NbtString,
)
from rsceda.export.wrap import concrete_for_net
from rsceda.sim.simulator import Simulator
from rsceda.sim.types import Block, BlockType, ComparatorMode, Direction, Vec3, WireSide

BlockStateKey = tuple[str, tuple[tuple[str, str], ...]]

AIR_KEY: BlockStateKey = ("minecraft:air", ())
QUARTZ_KEY: BlockStateKey = ("minecraft:smooth_quartz", ())
LANTERN_KEY: BlockStateKey = ("minecraft:sea_lantern", ())

FULL_SKY_LIGHT = bytes([0xFF] * 2048)
ZERO_BLOCK_LIGHT = bytes(2048)

# Exact non-stackable item counts in a 27-slot chest yielding comparator signal 0..15.
_CHEST_ITEMS_FOR_LEVEL: tuple[int, ...] = (
    0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 27
)


def _lever_or_button_props(
    attached: Direction, powered: bool
) -> tuple[tuple[str, str], ...]:
    if attached is Direction.DOWN:
        face, facing = "floor", "north"
    elif attached is Direction.UP:
        face, facing = "ceiling", "north"
    else:
        face, facing = "wall", attached.opposite.name.lower()
    return (
        ("face", face),
        ("facing", facing),
        ("powered", "true" if powered else "false"),
    )


def make_chest_block_entity(x: int, y: int, z: int, level: int) -> NbtCompound:
    """Create a 1.21 chest block entity encoding comparator signal strength ``level``."""
    item_count = _CHEST_ITEMS_FOR_LEVEL[max(0, min(15, level))]
    items = [
        NbtCompound(
            {
                "Slot": NbtByte(slot),
                "id": NbtString("minecraft:wooden_shovel"),
                "count": NbtInt(1),
            }
        )
        for slot in range(item_count)
    ]
    return NbtCompound(
        {
            "id": NbtString("minecraft:chest"),
            "x": NbtInt(x),
            "y": NbtInt(y),
            "z": NbtInt(z),
            "Items": NbtList(TAG_COMPOUND, items),
        }
    )


def make_comparator_block_entity(x: int, y: int, z: int, output_signal: int) -> NbtCompound:
    """Create a 1.21 comparator block entity storing ``OutputSignal``."""
    return NbtCompound(
        {
            "id": NbtString("minecraft:comparator"),
            "x": NbtInt(x),
            "y": NbtInt(y),
            "z": NbtInt(z),
            "OutputSignal": NbtInt(output_signal),
        }
    )


def translate_block_state(
    pos: Vec3,
    blk: Block,
    *,
    mx: int,
    my: int,
    mz: int,
    dust_conns: dict[Vec3, dict[Direction, WireSide]],
    simulator: Simulator | None,
    color_by_module: bool,
    nets_map: dict[Vec3, str],
) -> tuple[BlockStateKey, NbtCompound | None]:
    """Translate a RSCEDA ``Block`` into its Minecraft 1.21.1 state key and optional block entity."""
    kind = blk.kind
    if kind is BlockType.SOLID:
        if color_by_module and nets_map:
            net_name = nets_map.get(pos) or nets_map.get(Vec3(pos.x, pos.y + 1, pos.z))
            return (concrete_for_net(net_name), ()), None
        return ("minecraft:white_concrete", ()), None
    if kind is BlockType.GLASS:
        return ("minecraft:glass", ()), None
    if kind is BlockType.REDSTONE_BLOCK:
        return ("minecraft:redstone_block", ()), None
    if kind is BlockType.TARGET:
        pwr = simulator.get_signal_at(pos) if simulator is not None else 0
        return ("minecraft:target", (("power", str(pwr)),)), None
    if kind is BlockType.DUST:
        conns = dust_conns[pos]
        pwr = simulator.get_dust_power(pos) if simulator is not None else 0
        return (
            (
                "minecraft:redstone_wire",
                (
                    ("east", conns[Direction.EAST].value),
                    ("north", conns[Direction.NORTH].value),
                    ("power", str(pwr)),
                    ("south", conns[Direction.SOUTH].value),
                    ("west", conns[Direction.WEST].value),
                ),
            ),
            None,
        )
    if kind is BlockType.TORCH:
        assert blk.attached is not None
        lit = simulator.get_torch_lit(pos) if simulator is not None else True
        lit_s = "true" if lit else "false"
        if blk.attached is Direction.DOWN:
            return ("minecraft:redstone_torch", (("lit", lit_s),)), None
        return (
            (
                "minecraft:redstone_wall_torch",
                (("facing", blk.attached.opposite.name.lower()), ("lit", lit_s)),
            ),
            None,
        )
    if kind is BlockType.REPEATER:
        assert blk.facing is not None
        powered = simulator.get_repeater_powered(pos) if simulator is not None else False
        locked = simulator.get_repeater_locked(pos) if simulator is not None else False
        return (
            (
                "minecraft:repeater",
                (
                    ("delay", str(blk.delay)),
                    ("facing", blk.facing.opposite.name.lower()),
                    ("locked", "true" if locked else "false"),
                    ("powered", "true" if powered else "false"),
                ),
            ),
            None,
        )
    if kind is BlockType.COMPARATOR:
        assert blk.facing is not None
        comp_out = simulator.get_comparator_output(pos) if simulator is not None else 0
        mode_s = "subtract" if blk.mode is ComparatorMode.SUBTRACT else "compare"
        key: BlockStateKey = (
            "minecraft:comparator",
            (
                ("facing", blk.facing.opposite.name.lower()),
                ("mode", mode_s),
                ("powered", "true" if comp_out > 0 else "false"),
            ),
        )
        return key, make_comparator_block_entity(mx, my, mz, comp_out)
    if kind is BlockType.LAMP:
        lit = simulator.get_lamp_lit(pos) if simulator is not None else False
        return ("minecraft:redstone_lamp", (("lit", "true" if lit else "false"),)), None
    if kind is BlockType.LEVER:
        assert blk.attached is not None
        powered = simulator.get_lever_powered(pos) if simulator is not None else blk.powered
        return ("minecraft:lever", _lever_or_button_props(blk.attached, powered)), None
    if kind is BlockType.BUTTON:
        assert blk.attached is not None
        powered = simulator.get_button_powered(pos) if simulator is not None else False
        return ("minecraft:stone_button", _lever_or_button_props(blk.attached, powered)), None
    if kind is BlockType.SIGNAL_SOURCE:
        key = (
            "minecraft:chest",
            (("facing", "north"), ("type", "single"), ("waterlogged", "false")),
        )
        return key, make_chest_block_entity(mx, my, mz, blk.level)
    raise ValueError(f"Unsupported block kind for Anvil export: {kind}")


def _palette_entry_to_nbt(key: BlockStateKey) -> NbtCompound:
    name, props = key
    if not props:
        return NbtCompound({"Name": NbtString(name)})
    return NbtCompound(
        {
            "Name": NbtString(name),
            "Properties": NbtCompound({k: NbtString(v) for k, v in props}),
        }
    )


def pack_section_indices(indices: list[int], palette_len: int) -> NbtLongArray:
    """Pack 4096 section palette indices using Java 1.16+ non-spanning 64-bit longs."""
    bits = max(4, (palette_len - 1).bit_length())
    sign_bit = 1 << 63
    full_u64 = 1 << 64
    if bits == 4:
        longs: list[int] = [0] * 256
        for li in range(256):
            base = li << 4
            v = (
                indices[base]
                | (indices[base + 1] << 4)
                | (indices[base + 2] << 8)
                | (indices[base + 3] << 12)
                | (indices[base + 4] << 16)
                | (indices[base + 5] << 20)
                | (indices[base + 6] << 24)
                | (indices[base + 7] << 28)
                | (indices[base + 8] << 32)
                | (indices[base + 9] << 36)
                | (indices[base + 10] << 40)
                | (indices[base + 11] << 44)
                | (indices[base + 12] << 48)
                | (indices[base + 13] << 52)
                | (indices[base + 14] << 56)
                | (indices[base + 15] << 60)
            )
            longs[li] = v - full_u64 if v >= sign_bit else v
        return NbtLongArray(longs)

    per_long = 64 // bits
    num_longs = (4096 + per_long - 1) // per_long
    longs = [0] * num_longs
    for li in range(num_longs):
        base = li * per_long
        end = min(base + per_long, 4096)
        v = 0
        shift = 0
        for idx in range(base, end):
            v |= indices[idx] << shift
            shift += bits
        longs[li] = v - full_u64 if v >= sign_bit else v
    return NbtLongArray(longs)


def build_air_section_nbt(sy: int, *, full_bright: bool) -> NbtCompound:
    """Build a uniform-air 16x16x16 chunk section NBT compound."""
    entries: dict[str, Any] = {
        "Y": NbtByte(sy),
        "block_states": NbtCompound(
            {
                "palette": NbtList(
                    TAG_COMPOUND, [NbtCompound({"Name": NbtString("minecraft:air")})]
                )
            }
        ),
        "biomes": NbtCompound(
            {"palette": NbtList(TAG_STRING, [NbtString("minecraft:the_void")])}
        ),
    }
    if full_bright:
        entries["SkyLight"] = NbtByteArray(FULL_SKY_LIGHT)
        entries["BlockLight"] = NbtByteArray(ZERO_BLOCK_LIGHT)
    return NbtCompound(entries)


def build_section_nbt(
    sy: int,
    cells: list[tuple[int, BlockStateKey]],
    *,
    full_bright: bool,
) -> NbtCompound:
    """Build a populated 16x16x16 chunk section NBT compound with palette bit-packing."""
    palette_map: dict[BlockStateKey, int] = {AIR_KEY: 0}
    palette_keys: list[BlockStateKey] = [AIR_KEY]
    indices = [0] * 4096

    for local_idx, state_key in cells:
        pid = palette_map.get(state_key)
        if pid is None:
            pid = len(palette_keys)
            palette_map[state_key] = pid
            palette_keys.append(state_key)
        indices[local_idx] = pid

    bs_entries: dict[str, Any] = {
        "palette": NbtList(
            TAG_COMPOUND, [_palette_entry_to_nbt(k) for k in palette_keys]
        )
    }
    if len(palette_keys) > 1:
        bs_entries["data"] = pack_section_indices(indices, len(palette_keys))

    entries: dict[str, Any] = {
        "Y": NbtByte(sy),
        "block_states": NbtCompound(bs_entries),
        "biomes": NbtCompound(
            {"palette": NbtList(TAG_STRING, [NbtString("minecraft:the_void")])}
        ),
    }
    if full_bright:
        entries["SkyLight"] = NbtByteArray(FULL_SKY_LIGHT)
        entries["BlockLight"] = NbtByteArray(ZERO_BLOCK_LIGHT)
    return NbtCompound(entries)
