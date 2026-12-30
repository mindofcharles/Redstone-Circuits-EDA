"""Ultra-dense 3D vertical-stack binary + macro-routed RedCore-8 v3 hardware builders."""

from circuits.cpu8.hw.v3.control import CTRL_ROM_V3_WORDS, build_cpu8_control_v3
from circuits.cpu8.hw.v3.cpu import build_cpu8_v3

__all__ = [
    "CTRL_ROM_V3_WORDS",
    "build_cpu8_control_v3",
    "build_cpu8_v3",
]
