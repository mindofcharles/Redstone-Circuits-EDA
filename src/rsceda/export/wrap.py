"""Minecraft interactive lever/lamp module wrapping and concrete color palettes."""

from __future__ import annotations

from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, BlockType, Direction, Vec3

# Silicon-die color palette mapping module/net prefixes to opaque conductive concrete blocks.
MODULE_CONCRETE_PALETTE: tuple[tuple[str, str], ...] = (
    ("alu", "minecraft:blue_concrete"),
    ("rf", "minecraft:lime_concrete"),
    ("ram", "minecraft:orange_concrete"),
    ("irom", "minecraft:purple_concrete"),
    ("rom", "minecraft:purple_concrete"),
    ("ir_", "minecraft:magenta_concrete"),
    ("drom", "minecraft:magenta_concrete"),
    ("ctrl", "minecraft:yellow_concrete"),
    ("immgen", "minecraft:light_blue_concrete"),
    ("store_align", "minecraft:pink_concrete"),
    ("load_align", "minecraft:pink_concrete"),
    ("pc", "minecraft:cyan_concrete"),
    ("npc", "minecraft:cyan_concrete"),
    ("out_reg", "minecraft:red_concrete"),
    ("halt_ff", "minecraft:red_concrete"),
    ("wb", "minecraft:light_gray_concrete"),
    ("alua", "minecraft:light_gray_concrete"),
    ("alub", "minecraft:light_gray_concrete"),
    ("mem_src", "minecraft:light_gray_concrete"),
    ("shifter", "minecraft:cyan_concrete"),
    ("shl", "minecraft:cyan_concrete"),
    ("shr", "minecraft:green_concrete"),
    ("sh_l", "minecraft:cyan_concrete"),
    ("sh_r", "minecraft:green_concrete"),
    ("adder", "minecraft:orange_concrete"),
    ("op_dec", "minecraft:yellow_concrete"),
    ("and_", "minecraft:lime_concrete"),
    ("or_", "minecraft:light_blue_concrete"),
    ("xor_", "minecraft:purple_concrete"),
    ("slt", "minecraft:pink_concrete"),
    ("bp_", "minecraft:white_concrete"),
    ("demo_", "minecraft:light_gray_concrete"),
    ("r_", "minecraft:cyan_concrete"),
    ("ha", "minecraft:orange_concrete"),
    ("mres", "minecraft:blue_concrete"),
    ("mlog", "minecraft:light_blue_concrete"),
    ("bx", "minecraft:purple_concrete"),
    ("co_", "minecraft:yellow_concrete"),
    ("y_", "minecraft:lime_concrete"),
    ("inv", "minecraft:magenta_concrete"),
    ("sub", "minecraft:pink_concrete"),
    ("zero", "minecraft:red_concrete"),
    ("nz_", "minecraft:yellow_concrete"),
)


def concrete_for_net(net_name: str | None) -> str:
    """Return the Minecraft concrete block ID associated with a subsystem net prefix."""
    if not net_name:
        return "minecraft:white_concrete"
    stem = net_name
    for pfx in ("dut.", "core."):
        if stem.startswith(pfx):
            stem = stem[len(pfx) :]
    for prefix, block_id in MODULE_CONCRETE_PALETTE:
        if stem.startswith(prefix):
            return block_id
    return "minecraft:white_concrete"


def wrap_module_for_minecraft(
    module: Module,
    *,
    attach_input_levers: bool = True,
    attach_output_lamps: bool = True,
) -> Module:
    """Wrap a pure hardware Module with physical levers on inputs and optional lamps on outputs."""
    wrapper = Module(f"mc_{module.name}")
    inst = wrapper.place(module, at=(0, 0, 0), name="dut")

    def attach_lever(pin_pos: Vec3, signal_dir: Direction | None) -> Vec3:
        existing = wrapper.get_block(pin_pos)
        if existing.kind in (BlockType.LEVER, BlockType.BUTTON):
            return pin_pos
        if signal_dir is None:
            return pin_pos
        if signal_dir is Direction.DOWN:
            lever_pos = pin_pos.up(1)
            if wrapper.get_block(pin_pos).kind is BlockType.AIR:
                wrapper.set_block(pin_pos, Block.solid(), allow_shared_solid=True)
            wrapper.set_block(lever_pos, Block.lever(Direction.DOWN, powered=False))
            return lever_pos
        if signal_dir is Direction.UP:
            lever_pos = pin_pos.down(1)
            if wrapper.get_block(pin_pos).kind is BlockType.AIR:
                wrapper.set_block(pin_pos, Block.solid(), allow_shared_solid=True)
            wrapper.set_block(lever_pos, Block.lever(Direction.UP, powered=False))
            return lever_pos
        lever_pos = pin_pos.offset(signal_dir.opposite)
        floor_pos = lever_pos.down()
        floor_busy = wrapper.get_block(floor_pos).kind is not BlockType.AIR
        if not floor_busy:
            for hd in (Direction.NORTH, Direction.EAST, Direction.SOUTH, Direction.WEST, Direction.DOWN):
                nb = wrapper.get_block(floor_pos.offset(hd))
                if nb.kind not in (BlockType.AIR, BlockType.GLASS):
                    floor_busy = True
                    break
        host_wall = pin_pos.offset(signal_dir.opposite, 2)
        if floor_busy and wrapper.get_block(host_wall).kind is BlockType.AIR:
            wrapper.set_block(host_wall, Block.solid(), allow_shared_solid=True)
            wrapper.set_block(lever_pos, Block.lever(signal_dir.opposite, powered=False))
            return lever_pos
        if wrapper.get_block(floor_pos).kind is BlockType.AIR:
            wrapper.set_block(floor_pos, Block.solid(), allow_shared_solid=True)
        if wrapper.get_block(lever_pos).kind is BlockType.AIR:
            wrapper.set_block(lever_pos, Block.lever(Direction.DOWN, powered=False))
        return lever_pos

    def attach_lamp(pin_pos: Vec3, signal_dir: Direction | None) -> None:
        if signal_dir is None:
            return
        if not signal_dir.is_horizontal:
            lamp_pos = pin_pos.offset(signal_dir, 1)
            if wrapper.get_block(lamp_pos).kind is BlockType.AIR:
                wrapper.set_block(lamp_pos, Block.lamp())
            return
        rep_pos = pin_pos.offset(signal_dir, 1)
        lamp_pos = pin_pos.offset(signal_dir, 2)
        if (
            wrapper.get_block(rep_pos).kind is BlockType.AIR
            and wrapper.get_block(lamp_pos).kind is BlockType.AIR
        ):
            if wrapper.get_block(rep_pos.down()).kind is BlockType.AIR:
                wrapper.set_block(rep_pos.down(), Block.solid(), allow_shared_solid=True)
            wrapper.set_block(rep_pos, Block.repeater(signal_dir, delay=1))
            if wrapper.get_block(lamp_pos.down()).kind is BlockType.AIR:
                wrapper.set_block(lamp_pos.down(), Block.solid(), allow_shared_solid=True)
            wrapper.set_block(lamp_pos, Block.lamp())

    for name, port in inst.ports.items():
        if port.direction is PortDirection.INPUT:
            drv = attach_lever(port.pos, port.signal_dir) if attach_input_levers else port.pos
            wrapper.add_port(name, drv, PortDirection.INPUT, signal_dir=port.signal_dir)
        else:
            if attach_output_lamps:
                attach_lamp(port.pos, port.signal_dir)
            wrapper.add_port(name, port.pos, port.direction, signal_dir=port.signal_dir)

    for name, bus in inst.buses.items():
        if bus.direction is PortDirection.INPUT:
            drvs = [
                attach_lever(p, bus.bit_signal_dir(i)) if attach_input_levers else p
                for i, p in enumerate(bus.positions)
            ]
            wrapper.add_bus(
                name,
                drvs,
                PortDirection.INPUT,
                signal_dir=bus.signal_dir,
                signal_dirs=bus.signal_dirs,
            )
        else:
            if attach_output_lamps:
                for i, p in enumerate(bus.positions):
                    attach_lamp(p, bus.bit_signal_dir(i))
            wrapper.add_bus(
                name,
                bus.positions,
                bus.direction,
                signal_dir=bus.signal_dir,
                signal_dirs=bus.signal_dirs,
            )

    return wrapper


__all__ = [
    "MODULE_CONCRETE_PALETTE",
    "concrete_for_net",
    "wrap_module_for_minecraft",
]
