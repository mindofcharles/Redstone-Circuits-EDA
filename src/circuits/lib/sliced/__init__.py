"""2-wide (col_pitch=2) pure-binary bit-sliced datapath primitives for 3D v2 CPUs."""

from circuits.lib.sliced.adder import (
    build_sliced_adder,
    place_3wide_xor_ha,
    place_carry_stage,
    place_input_align,
)
from circuits.lib.sliced.alu import build_sliced_alu
from circuits.lib.sliced.alu_core import build_sliced_alu_core, build_sliced_alu_ctrl
from circuits.lib.sliced.bus3d import (
    build_sliced_latch,
    build_sliced_reset_register,
    place_bus_down_shaft,
    place_bus_run_z,
    place_bus_shift_x,
    place_bus_up_shaft,
)
from circuits.lib.sliced.highway3d import (
    place_bus_down_from_northbound,
    place_bus_t_down,
    place_bus_t_up,
    place_bus_u_turn_west,
    tap_up_shaft_z,
    wire_highway_lane,
)
from circuits.lib.sliced.mux import (
    build_sliced_mux2,
    build_sliced_mux3,
    build_sliced_mux4,
    place_2wide_gate_rail,
)
from circuits.lib.sliced.register import build_sliced_register
from circuits.lib.sliced.shifter import build_sliced_shifter
from circuits.lib.sliced.spine_connect import (
    connect_north_pins_to_spine,
    connect_south_pins_to_spine,
    connect_spine_bus_to_south_pins,
    connect_spine_to_east_pin,
    route_scalar_x,
    route_scalar_z,
    tap_south_bus_bits_west,
)
from circuits.lib.sliced.spine_router import WestSpineRouter, place_vertical_shift_x

__all__ = [
    "WestSpineRouter",
    "build_sliced_adder",
    "build_sliced_alu",
    "build_sliced_alu_core",
    "build_sliced_alu_ctrl",
    "build_sliced_latch",
    "build_sliced_mux2",
    "build_sliced_mux3",
    "build_sliced_mux4",
    "build_sliced_register",
    "build_sliced_reset_register",
    "build_sliced_shifter",
    "connect_north_pins_to_spine",
    "connect_south_pins_to_spine",
    "connect_spine_bus_to_south_pins",
    "connect_spine_to_east_pin",
    "place_2wide_gate_rail",
    "place_3wide_xor_ha",
    "place_bus_down_from_northbound",
    "place_bus_down_shaft",
    "place_bus_run_z",
    "place_bus_shift_x",
    "place_bus_t_down",
    "place_bus_t_up",
    "place_bus_u_turn_west",
    "place_bus_up_shaft",
    "place_carry_stage",
    "place_input_align",
    "place_vertical_shift_x",
    "route_scalar_x",
    "route_scalar_z",
    "tap_south_bus_bits_west",
    "tap_up_shaft_z",
    "wire_highway_lane",
]
