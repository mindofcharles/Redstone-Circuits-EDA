"""Three-dimensional Redstone EDA framework: standard cells, netlist IR, 3D PnR compiler."""

from rsceda.eda.compiler import CompileResult, CompileStats, compile_netlist_3d, count_dead_end_wires
from rsceda.eda.config import (
    DEFAULT_AUTO_MACRO_MARGINS,
    DEFAULT_MACRO_MARGINS,
    CellFlowConfig,
    MacroFlowConfig,
    MarginSpec,
    PlaceConfig,
    RouteConfig,
)
from rsceda.eda.design import (
    Design,
    DesignCompileResult,
    MacroBusRef,
    MacroHandle,
    MacroPinRef,
    Signal,
    SignalBus,
)
from rsceda.eda.glass_opt import GlassOptStats, optimize_glass_supports
from rsceda.eda.macro_flow import MacroFlowResult, run_macro_flow
from rsceda.eda.macro_placer import (
    MacroConnection,
    MacroPlacementConstraint,
    MacroPlacementResult,
    MacroSpec,
    place_macros_3d,
)
from rsceda.eda.macro_router import MacroNet, MacroPin, MacroRouteResult, route_macros_3d
from rsceda.eda.netlist import CellInstance, Net, Netlist, PinRef
from rsceda.eda.passes import DensityAuditPass, GlassOptPass, PostOptContext, PostOptPass
from rsceda.eda.placer import PlacedCell, PlacementResult, estimate_compact_box, place_3d_compact
from rsceda.eda.router import RouteNetSpec, RoutedNet, RoutingResult, TerminalPin, route_3d_pathfinder
from rsceda.eda.stdcell import CellPin, OrientedCell, StdCell, StdCellLibrary

__all__ = [
    "CellFlowConfig",
    "CellInstance",
    "CellPin",
    "CompileResult",
    "CompileStats",
    "DEFAULT_AUTO_MACRO_MARGINS",
    "DEFAULT_MACRO_MARGINS",
    "DensityAuditPass",
    "Design",
    "DesignCompileResult",
    "GlassOptPass",
    "GlassOptStats",
    "MacroBusRef",
    "MacroConnection",
    "MacroFlowConfig",
    "MacroFlowResult",
    "MacroHandle",
    "MacroNet",
    "MacroPin",
    "MacroPinRef",
    "MacroPlacementConstraint",
    "MacroPlacementResult",
    "MacroRouteResult",
    "MacroSpec",
    "MarginSpec",
    "Net",
    "Netlist",
    "OrientedCell",
    "PinRef",
    "PlaceConfig",
    "PlacedCell",
    "PlacementResult",
    "PostOptContext",
    "PostOptPass",
    "RouteConfig",
    "RouteNetSpec",
    "RoutedNet",
    "RoutingResult",
    "Signal",
    "SignalBus",
    "StdCell",
    "StdCellLibrary",
    "TerminalPin",
    "compile_netlist_3d",
    "count_dead_end_wires",
    "estimate_compact_box",
    "optimize_glass_supports",
    "place_3d_compact",
    "place_macros_3d",
    "route_3d_pathfinder",
    "route_macros_3d",
    "run_macro_flow",
]
