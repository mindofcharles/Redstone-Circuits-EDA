"""3D bit-sliced high-density v2 hardware implementation of RedCore-8."""

from circuits.cpu8.hw.v2.control import build_cpu8_control_v2
from circuits.cpu8.hw.v2.cpu import build_cpu8_v2
from circuits.cpu8.hw.v2.immgen import build_cpu8_immgen

__all__ = ["build_cpu8_control_v2", "build_cpu8_immgen", "build_cpu8_v2"]
