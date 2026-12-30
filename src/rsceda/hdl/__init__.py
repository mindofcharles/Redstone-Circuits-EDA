"""Modular 3D Redstone hardware description, routing, backplane, and verification framework."""

from rsceda.hdl.abutment import (
    DensityReport,
    connect_abutted_bus_z,
    measure_occupancy,
    place_face_abutted,
    tile_blades_z,
)
from rsceda.hdl.backplane import BackplaneNet, BackplaneRouter
from rsceda.hdl.harness import (
    CircuitHarness,
    WaveformRecorder,
    render_layer_ascii,
)
from rsceda.hdl.keepout import (
    horizontal_lever_keepout,
    io_keepout,
    output_lamp_keepout,
)
from rsceda.hdl.module import (
    Bus,
    CollisionError,
    CrosstalkError,
    CrosstalkIssue,
    Module,
    PlacedInstance,
    Port,
    PortDirection,
)
from rsceda.hdl.routing import (
    RouteResult,
    place_glass_ladder,
    place_staircase,
    place_torch_tower,
    route_bus,
    route_manhattan,
    route_straight,
)

__all__ = [
    "BackplaneNet",
    "BackplaneRouter",
    "Bus",
    "CircuitHarness",
    "CollisionError",
    "CrosstalkError",
    "CrosstalkIssue",
    "DensityReport",
    "Module",
    "PlacedInstance",
    "Port",
    "PortDirection",
    "RouteResult",
    "WaveformRecorder",
    "connect_abutted_bus_z",
    "horizontal_lever_keepout",
    "io_keepout",
    "measure_occupancy",
    "output_lamp_keepout",
    "place_face_abutted",
    "place_glass_ladder",
    "place_staircase",
    "place_torch_tower",
    "render_layer_ascii",
    "route_bus",
    "route_manhattan",
    "route_straight",
    "tile_blades_z",
]
