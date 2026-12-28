"""Minecraft Java Edition 1.21.1 Anvil (.mca) world save exporter."""

from __future__ import annotations

import shutil
import struct
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

from rsceda.export.block_states import (
    LANTERN_KEY,
    QUARTZ_KEY,
    BlockStateKey,
    build_air_section_nbt,
    build_section_nbt,
    translate_block_state,
)
from rsceda.export.nbt import (
    TAG_COMPOUND,
    TAG_STRING,
    NbtByte,
    NbtCompound,
    NbtDouble,
    NbtFloat,
    NbtInt,
    NbtList,
    NbtLong,
    NbtString,
    encode_nbt,
    encode_nbt_gzip,
)
from rsceda.export.wrap import wrap_module_for_minecraft
from rsceda.hdl.module import Module
from rsceda.sim.simulator import Simulator
from rsceda.sim.types import BlockType, Vec3
from rsceda.sim.world import World

MC_DATA_VERSION = 3955
MC_VERSION_NAME = "1.21.1"
ANVIL_LEVEL_VERSION = 19133
MIN_SECTION_Y = -4  # Y = -64
MAX_SECTION_Y = 19  # Y = 319


@dataclass(frozen=True)
class AnvilExportStats:
    """Summary statistics produced by an Anvil world export."""

    output_dir: Path
    level_name: str
    data_version: int
    blocks_exported: int
    chunks_written: int
    regions_written: int
    block_entities_written: int
    spawn_pos: Vec3
    elapsed_seconds: float


def _build_level_dat(level_name: str, spawn: Vec3) -> NbtCompound:
    now_ms = int(time.time() * 1000)
    overworld_gen = NbtCompound(
        {
            "type": NbtString("minecraft:flat"),
            "settings": NbtCompound(
                {
                    "biome": NbtString("minecraft:the_void"),
                    "features": NbtByte(0),
                    "lakes": NbtByte(0),
                    "layers": NbtList(
                        TAG_COMPOUND,
                        [
                            NbtCompound(
                                {
                                    "block": NbtString("minecraft:air"),
                                    "height": NbtInt(1),
                                }
                            )
                        ],
                    ),
                    "structure_overrides": NbtList(TAG_STRING, []),
                }
            ),
        }
    )
    nether_gen = NbtCompound(
        {
            "type": NbtString("minecraft:noise"),
            "settings": NbtString("minecraft:nether"),
            "biome_source": NbtCompound(
                {
                    "type": NbtString("minecraft:multi_noise"),
                    "preset": NbtString("minecraft:nether"),
                }
            ),
        }
    )
    end_gen = NbtCompound(
        {
            "type": NbtString("minecraft:noise"),
            "settings": NbtString("minecraft:end"),
            "biome_source": NbtCompound(
                {"type": NbtString("minecraft:the_end")}
            ),
        }
    )

    data = NbtCompound(
        {
            "DataVersion": NbtInt(MC_DATA_VERSION),
            "version": NbtInt(ANVIL_LEVEL_VERSION),
            "Version": NbtCompound(
                {
                    "Id": NbtInt(MC_DATA_VERSION),
                    "Name": NbtString(MC_VERSION_NAME),
                    "Series": NbtString("main"),
                    "Snapshot": NbtByte(0),
                }
            ),
            "LevelName": NbtString(level_name),
            "GameType": NbtInt(1),
            "allowCommands": NbtByte(1),
            "Difficulty": NbtByte(0),
            "DifficultyLocked": NbtByte(0),
            "hardcore": NbtByte(0),
            "initialized": NbtByte(1),
            "WasModded": NbtByte(0),
            "LastPlayed": NbtLong(now_ms),
            "Time": NbtLong(6000),
            "DayTime": NbtLong(6000),
            "raining": NbtByte(0),
            "rainTime": NbtInt(0),
            "thundering": NbtByte(0),
            "thunderTime": NbtInt(0),
            "clearWeatherTime": NbtInt(1_000_000),
            "SpawnX": NbtInt(spawn.x),
            "SpawnY": NbtInt(spawn.y),
            "SpawnZ": NbtInt(spawn.z),
            "SpawnAngle": NbtFloat(0.0),
            "BorderCenterX": NbtDouble(0.0),
            "BorderCenterZ": NbtDouble(0.0),
            "BorderSize": NbtDouble(60_000_000.0),
            "BorderSafeZone": NbtDouble(5.0),
            "BorderWarningBlocks": NbtDouble(5.0),
            "BorderWarningTime": NbtDouble(15.0),
            "BorderDamagePerBlock": NbtDouble(0.2),
            "DataPacks": NbtCompound(
                {
                    "Enabled": NbtList(TAG_STRING, [NbtString("vanilla")]),
                    "Disabled": NbtList(TAG_STRING, []),
                }
            ),
            "enabled_features": NbtList(TAG_STRING, [NbtString("minecraft:vanilla")]),
            "GameRules": NbtCompound(
                {
                    "doDaylightCycle": NbtString("false"),
                    "doWeatherCycle": NbtString("false"),
                    "doMobSpawning": NbtString("false"),
                    "doFireTick": NbtString("false"),
                    "doInsomnia": NbtString("false"),
                    "doTraderSpawning": NbtString("false"),
                    "doPatrolSpawning": NbtString("false"),
                    "randomTickSpeed": NbtString("0"),
                }
            ),
            "WorldGenSettings": NbtCompound(
                {
                    "bonus_chest": NbtByte(0),
                    "generate_features": NbtByte(0),
                    "seed": NbtLong(0),
                    "dimensions": NbtCompound(
                        {
                            "minecraft:overworld": NbtCompound(
                                {
                                    "type": NbtString("minecraft:overworld"),
                                    "generator": overworld_gen,
                                }
                            ),
                            "minecraft:the_nether": NbtCompound(
                                {
                                    "type": NbtString("minecraft:the_nether"),
                                    "generator": nether_gen,
                                }
                            ),
                            "minecraft:the_end": NbtCompound(
                                {
                                    "type": NbtString("minecraft:the_end"),
                                    "generator": end_gen,
                                }
                            ),
                        }
                    ),
                }
            ),
        }
    )
    return NbtCompound({"Data": data})


def _write_region_file(
    region_path: Path,
    chunks_in_region: dict[tuple[int, int], bytes],
    timestamp: int,
) -> None:
    locations = bytearray(4096)
    timestamps = bytearray(4096)
    body = bytearray()
    next_sector = 2

    for (cx, cz), compressed_payload in chunks_in_region.items():
        slot = (cx & 31) + ((cz & 31) << 5)
        record_len = 1 + len(compressed_payload)
        total_bytes = 4 + record_len
        sector_count = (total_bytes + 4095) // 4096
        if sector_count > 255:
            raise ValueError(
                f"Chunk ({cx}, {cz}) exceeds maximum 255 Anvil sectors ({sector_count})"
            )

        loc_val = (next_sector << 8) | sector_count
        struct.pack_into(">I", locations, slot * 4, loc_val)
        struct.pack_into(">I", timestamps, slot * 4, timestamp)

        body.extend(struct.pack(">IB", record_len, 2))
        body.extend(compressed_payload)
        pad = sector_count * 4096 - total_bytes
        if pad:
            body.extend(bytes(pad))
        next_sector += sector_count

    with open(region_path, "wb") as fh:
        fh.write(locations)
        fh.write(timestamps)
        fh.write(body)


def export_world_to_anvil(
    source: World | Module,
    output_dir: str | Path,
    *,
    level_name: str = "RSCEDA World",
    y_offset: int = 64,
    simulator: Simulator | None = None,
    color_by_module: bool = True,
    full_bright: bool = True,
    spawn_pos: Vec3 | tuple[int, int, int] | None = None,
    add_viewing_platform: bool = True,
    overwrite: bool = True,
) -> AnvilExportStats:
    """Export a ``World`` or ``Module`` directly into a Minecraft Java 1.21.1 save folder."""
    t0 = time.perf_counter()
    out_path = Path(output_dir)
    if out_path.exists():
        if not overwrite:
            raise FileExistsError(f"Output world directory already exists: {out_path}")
        shutil.rmtree(out_path)

    nets_map: dict[Vec3, str] = {}
    if isinstance(source, Module):
        world = source.to_world(validate=False, verify_crosstalk=False)
        if color_by_module:
            nets_map = source._nets
    else:
        world = source

    bounds = world.bounds()
    if bounds is not None:
        lo, hi = bounds
        if lo.y + y_offset < -64 or hi.y + y_offset > 319:
            raise ValueError(
                f"Exported Y range [{lo.y + y_offset}, {hi.y + y_offset}] exceeds "
                "Minecraft 1.21.1 Overworld limits [-64, 319]"
            )
    else:
        lo = hi = Vec3(0, 0, 0)

    if spawn_pos is None:
        spawn = Vec3(lo.x - 6, max(-60, lo.y + y_offset + 4), (lo.z + hi.z) // 2)
    else:
        spawn = spawn_pos if isinstance(spawn_pos, Vec3) else Vec3(*spawn_pos)

    dust_conns = world.compute_all_dust_connections()

    regions: dict[
        tuple[int, int],
        dict[tuple[int, int], dict[int, list[tuple[int, BlockStateKey]]]],
    ] = {}
    chunk_block_entities: dict[tuple[int, int], list[NbtCompound]] = {}

    def put_block(mx: int, my: int, mz: int, key: BlockStateKey) -> None:
        cx = mx >> 4
        cz = mz >> 4
        rx = cx >> 5
        rz = cz >> 5
        sy = my >> 4
        local_idx = ((my & 15) << 8) | ((mz & 15) << 4) | (mx & 15)
        reg = regions.get((rx, rz))
        if reg is None:
            reg = {}
            regions[(rx, rz)] = reg
        chk = reg.get((cx, cz))
        if chk is None:
            chk = {}
            reg[(cx, cz)] = chk
        sec = chk.get(sy)
        if sec is None:
            sec = []
            chk[sy] = sec
        sec.append((local_idx, key))

    blocks_exported = 0
    block_entities_written = 0

    for pos, blk in world._blocks.items():
        if blk.kind is BlockType.AIR:
            continue
        mx = pos.x
        my = pos.y + y_offset
        mz = pos.z
        blocks_exported += 1

        state_key, block_entity = translate_block_state(
            pos,
            blk,
            mx=mx,
            my=my,
            mz=mz,
            dust_conns=dust_conns,
            simulator=simulator,
            color_by_module=color_by_module,
            nets_map=nets_map,
        )
        if block_entity is not None:
            chunk_block_entities.setdefault((mx >> 4, mz >> 4), []).append(block_entity)
            block_entities_written += 1
        put_block(mx, my, mz, state_key)

    if add_viewing_platform and spawn.y - 1 >= -64:
        py = spawn.y - 1
        for dx in range(-2, 3):
            for dz in range(-2, 3):
                px, pz = spawn.x + dx, spawn.z + dz
                if Vec3(px, py - y_offset, pz) in world._blocks:
                    continue
                is_corner = abs(dx) == 2 and abs(dz) == 2
                put_block(px, py, pz, LANTERN_KEY if is_corner else QUARTZ_KEY)

    air_sections: dict[int, NbtCompound] = {
        sy: build_air_section_nbt(sy, full_bright=full_bright)
        for sy in range(MIN_SECTION_Y, MAX_SECTION_Y + 1)
    }

    region_dir = out_path / "region"
    region_dir.mkdir(parents=True, exist_ok=True)
    now_sec = int(time.time())
    chunks_written = 0

    for (rx, rz), reg_chunks in regions.items():
        compressed_map: dict[tuple[int, int], bytes] = {}
        for (cx, cz), sec_map in reg_chunks.items():
            sections_nbt = [
                build_section_nbt(sy, sec_map[sy], full_bright=full_bright)
                if sy in sec_map
                else air_sections[sy]
                for sy in range(MIN_SECTION_Y, MAX_SECTION_Y + 1)
            ]
            bes = chunk_block_entities.get((cx, cz), [])
            chunk_nbt = NbtCompound(
                {
                    "DataVersion": NbtInt(MC_DATA_VERSION),
                    "xPos": NbtInt(cx),
                    "yPos": NbtInt(MIN_SECTION_Y),
                    "zPos": NbtInt(cz),
                    "Status": NbtString("minecraft:full"),
                    "LastUpdate": NbtLong(0),
                    "InhabitedTime": NbtLong(0),
                    "isLightOn": NbtByte(1 if full_bright else 0),
                    "sections": NbtList(TAG_COMPOUND, sections_nbt),
                    "block_entities": NbtList(TAG_COMPOUND, bes),
                    "block_ticks": NbtList(TAG_COMPOUND, []),
                    "fluid_ticks": NbtList(TAG_COMPOUND, []),
                }
            )
            compressed_map[(cx, cz)] = zlib.compress(encode_nbt(chunk_nbt), level=4)
            chunks_written += 1

        _write_region_file(region_dir / f"r.{rx}.{rz}.mca", compressed_map, now_sec)

    level_bytes = encode_nbt_gzip(_build_level_dat(level_name, spawn))
    (out_path / "level.dat").write_bytes(level_bytes)

    return AnvilExportStats(
        output_dir=out_path,
        level_name=level_name,
        data_version=MC_DATA_VERSION,
        blocks_exported=blocks_exported,
        chunks_written=chunks_written,
        regions_written=len(regions),
        block_entities_written=block_entities_written,
        spawn_pos=spawn,
        elapsed_seconds=time.perf_counter() - t0,
    )


__all__ = [
    "ANVIL_LEVEL_VERSION",
    "AnvilExportStats",
    "MC_DATA_VERSION",
    "MC_VERSION_NAME",
    "export_world_to_anvil",
    "wrap_module_for_minecraft",
]
