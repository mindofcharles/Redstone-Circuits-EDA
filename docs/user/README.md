# User Guides

This directory contains task-oriented guides for building, verifying, and exporting custom Redstone circuits and programs with `rsceda`.

## Choosing a Workflow

Select the workflow that matches the scale and abstraction level of the target design.

| Workflow | Entry Points | Intended Use | Guide |
| :--- | :--- | :--- | :--- |
| Automated three-dimensional synthesis | `rsceda.eda.Netlist`, `compile_netlist_3d`, `CellFlowConfig`, `circuits.stdcells` | Coordinate-free combinational and small sequential modules (roughly `1` to `40` standard cells) | [Automated Three-Dimensional EDA Quickstart](quickstart_eda.md) |
| Mixed macro and logic HDL | `rsceda.eda.Design`, `DenseTech`, `MacroFlowConfig`, `place_macros_3d` | Coordinate-free subsystems combining dense library macros (RAM, ROM, ALU, mux) with custom logic and selectable algorithms | [Mixed Macro and Logic HDL Design](mixed_hdl_design.md) |
| Low-level three-dimensional HDL | `rsceda.hdl.Module`, `circuits.lib`, `CircuitHarness`, `BackplaneRouter` | Explicit voxel-level layouts, custom standard cells, waveform inspection, and manual multi-module wiring | [HDL Construction, Verification, and Custom Cells](hdl_and_verification.md) |
| Custom processor programs | `circuits.cpu8`, `circuits.rv32i`, `rsceda` CLI (`run` / `export`) | Assembly programs on `RedCore-8` and bare-metal C or ELF32 binaries on `RV32I` | [Running Custom Programs on RedCore-8 and RV32I](custom_programs.md) |

## Prerequisites

All Python examples assume execution from the repository root using the project virtual environment (`./venv/bin/python`), which resolves `rsceda`, `circuits`, and `cli` from `src/`.

If running outside that virtual environment, set `PYTHONPATH=src` or install the package in editable mode from `pyproject.toml` (which also installs the `rsceda` command-line executable).

For reference specifications of the underlying physics, architecture, circuit library, and CLI options, see the documents in [`docs/`](../architecture.md).
