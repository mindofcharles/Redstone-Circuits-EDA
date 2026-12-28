# Minecraft Java Edition Minimal Redstone Specification

This document specifies the exact three-dimensional Redstone physics implemented by `rsceda`.

All rules follow Minecraft Java Edition (versions `1.16` through `1.21`) for a minimal, deterministic, Turing-complete subset of components that excludes moving blocks and version-dependent or update-order-dependent mechanics.

## Time Model

Simulation time advances in discrete game ticks (`gt`), where twenty game ticks equal one second.

One Redstone tick (`rt`) equals two game ticks (`2 gt`).

All delayed transitions are scheduled in a deterministic priority queue ordered by target game tick, vanilla tile-tick priority, and deterministic scheduling order.

A stateful component may hold at most one pending scheduled tick at a time, matching vanilla Minecraft's block-tick deduplication behavior.

## Supported Block Types

Every block occupies an integer coordinate `(x, y, z)` in a sparse three-dimensional grid, with absent coordinates treated as `AIR`.

- **`AIR`**: Empty non-conductive space.
- **`SOLID`**: Opaque conductive full block capable of carrying strong and weak Redstone power and supporting all top-mounted and side-mounted components.
- **`TARGET`**: Opaque conductive full block identical to `SOLID`, except that adjacent horizontal Redstone dust automatically redirects into it.
- **`GLASS`**: Non-conductive transparent full-top block that cannot carry Redstone power, supports top-mounted Redstone dust, repeaters, comparators, and floor torches, allows Redstone dust signals to step upward onto it, and blocks Redstone dust signals from stepping downward off it.
- **`DUST`**: Redstone wire transmitting signal strength from `0` to `15`, attenuating by `1` per wire hop.
- **`TORCH`**: Redstone torch mounted on a floor (`attached = DOWN`) or on a horizontal side of a conductive solid block (`attached` in `NORTH`, `EAST`, `SOUTH`, `WEST`), acting as a logic inverter with a `2 gt` (`1 rt`) delay.
- **`REPEATER`**: Directional Redstone diode with signal output `facing` in the horizontal plane and configurable delay from `1` to `4` Redstone ticks (`2`, `4`, `6`, or `8 gt`), supporting side locking and vanilla pulse lengthening.
- **`COMPARATOR`**: Directional analog Redstone diode with signal output `facing` in the horizontal plane, `2 gt` (`1 rt`) delay, and either `COMPARE` or `SUBTRACT` mode.
- **`LEVER`**: Externally controllable binary switch attached to any of the six faces of a conductive solid block.
- **`BUTTON`**: Externally triggerable pulse switch attached to any of the six faces of a conductive solid block, remaining active for `pulse_gt` game ticks (default `20 gt` for a stone button).
- **`REDSTONE_BLOCK`**: Permanent strength-`15` signal source that directly powers adjacent Redstone dust and components without powering adjacent conductive solid blocks.
- **`SIGNAL_SOURCE`**: Non-conductive fixed analog container signal source emitting a configured strength from `0` to `15` when read by the rear of a Redstone comparator directly or through one intervening conductive solid block.
- **`LAMP`**: Opaque conductive Redstone lamp that lights immediately (`0 gt`) when powered and turns off `4 gt` (`2 rt`) after losing power.

## Placement Validation Rules

The world validator enforces physical support rules matching Minecraft Java Edition so simulated circuits satisfy in-game block placement requirements.

- `DUST`, `REPEATER`, and `COMPARATOR` require a full top-supporting block directly below (`SOLID`, `TARGET`, `LAMP`, `GLASS`, `REDSTONE_BLOCK`, or `SIGNAL_SOURCE`).
- Floor-mounted `TORCH` requires a full top-supporting block directly below, while wall-mounted `TORCH` requires a conductive solid block (`SOLID`, `TARGET`, or `LAMP`) on its attached side and may never attach upward to a ceiling.
- `LEVER` and `BUTTON` require a conductive solid block (`SOLID`, `TARGET`, or `LAMP`) on their attached side.

## Redstone Dust Connectivity and Redirection

For each `DUST` block at position `p`, horizontal side connections (`NONE`, `SIDE`, or `UP`) are computed from surrounding block types using Java Edition 1.16+ rules.

- A horizontal side `d` connects as `UP` if the block above `p` is not a conductor, the neighbor at `p + d` can support top dust, and `p + d + UP` contains `DUST`.
- Otherwise, side `d` connects as `SIDE` if the neighbor at `p + d` is `DUST`, `TARGET`, `TORCH`, `LEVER`, `BUTTON`, `REDSTONE_BLOCK`, `COMPARATOR`, or a `REPEATER` whose axis aligns with `d` (front or rear only).
- Otherwise, side `d` connects as `SIDE` if the neighbor at `p + d` is not a conductor and `p + d + DOWN` contains `DUST`.
- If no horizontal side connects, the dust expands to a cross (`SIDE` on all four horizontal sides) unless explicitly configured with `dot = True`, in which case all four horizontal sides remain `NONE`.
- If exactly one horizontal side connects, the opposite horizontal side also becomes `SIDE` so the dust forms a straight line pointing into the opposite block.

## Signal Propagation Rules

Within each game tick, instantaneous combinational signals resolve strictly in three acyclic stages.

### Stage 1: Strong Power on Conductive Blocks

A conductive block (`SOLID`, `TARGET`, or `LAMP`) at position `b` receives strong power equal to the maximum of all direct non-dust power injections into `b`.

- A powered `REPEATER` pointing directly into `b` injects strength `15`.
- A `COMPARATOR` pointing directly into `b` injects its current output strength (`0` to `15`).
- A lit `TORCH` located directly below `b` (`b + DOWN`) injects strength `15`.
- An active `LEVER` or `BUTTON` attached directly to `b` injects strength `15`.

### Stage 2: Redstone Dust Signal Strength

Each `DUST` block receives zero-distance power injection from adjacent strong-powered conductors, adjacent `REDSTONE_BLOCK` blocks, adjacent lit `TORCH` blocks, adjacent active `LEVER` or `BUTTON` blocks, and adjacent `REPEATER` or `COMPARATOR` outputs pointing directly into the dust.

Signal strength propagates between adjacent `DUST` blocks with attenuation `-1` per step along three directed adjacency rules.

- Horizontal adjacency between two `DUST` blocks propagates in both directions.
- From a lower dust `p_low` to an upper diagonal dust `p_high = p_low + d + UP`, signal propagates whenever the block directly above `p_low` is not a conductor, regardless of whether the supporting block beneath `p_high` is `SOLID` or `GLASS`.
- From an upper diagonal dust `p_high` down to a lower dust `p_low`, signal propagates only when the block directly above `p_low` is not a conductor and the supporting block beneath `p_high` is a conductor (`SOLID`, `TARGET`, or `LAMP`), which causes `GLASS` to act as a one-way upward vertical diode.

### Stage 3: Weak and Total Power on Conductive Blocks

A conductive block `b` receives weak power equal to the maximum strength of any `DUST` directly above `b` (`b + UP`) and any horizontally adjacent `DUST` whose computed connection on the side facing `b` is not `NONE`.

The total power of conductive block `b` is `max(strong_power(b), weak_power(b))`.

Conductive blocks pass strong power to adjacent `DUST` and total power to adjacent active components, meaning a weakly powered solid block can drive torches, repeaters, comparators, and lamps, but can never power adjacent Redstone dust.

## Component Behavior and Scheduling

### Redstone Torch

A `TORCH` reads the power of its attached host block (`total_power` if conductive, or `15` if mounted on a `REDSTONE_BLOCK`).

When the host power disagrees with `not lit` and no tick is already pending, the torch schedules a tick `2 gt` later at priority `0`.

If a single torch toggles `8` or more times within a `60 gt` rolling window, the simulator flags a burnout diagnostic because burnout clocks are outside the stable subset.

### Redstone Repeater

A `REPEATER` reads its rear input from `rear = p - facing`, accepting `total_power(rear)` for conductive blocks or direct signal from `DUST`, `TORCH`, `LEVER`, `BUTTON`, `REDSTONE_BLOCK`, or an aligned `REPEATER`/`COMPARATOR` output.

A `REPEATER` is locked whenever a powered `REPEATER` or nonzero `COMPARATOR` on its left or right side points directly into the repeater's side.

While unlocked, if the desired state differs from the current `powered` state and no tick is pending, the repeater schedules a tick `2 * delay` game ticks later using vanilla tile-tick priorities: `-3` when facing the rear or side of another diode, `-2` when currently powered, and `-1` when currently unpowered.

When a scheduled tick executes while unlocked, if the repeater is unpowered it turns on and immediately schedules a turn-off tick `2 * delay` game ticks later if the rear input is already low, reproducing vanilla pulse lengthening.

### Redstone Comparator

A `COMPARATOR` computes its rear signal from `rear = p - facing`.

If `rear` is a `SIGNAL_SOURCE`, the rear signal equals its configured level.

Otherwise, the rear signal starts as the standard diode rear signal; if that signal is strictly less than `15`, `rear` is a conductive block, and `rear - facing` is a `SIGNAL_SOURCE`, the comparator reads the `SIGNAL_SOURCE` level through the conductive block.

A `COMPARATOR` computes its side signal as the maximum of left and right inputs, accepting signals only from `DUST`, `REDSTONE_BLOCK`, or a `REPEATER`/`COMPARATOR` pointing directly into its side.

In `COMPARE` mode, the target output is `rear` if `rear >= side` and `0` otherwise.

In `SUBTRACT` mode, the target output is `max(0, rear - side)`.

When the target output differs from the current output and no tick is pending, the comparator schedules a tick `2 gt` later with priority `-2` if pointing into another diode and `-1` otherwise.

### Redstone Lamp

A `LAMP` is a conductive block that checks whether it is powered directly, weakly, or by any adjacent signal-emitting block or strongly powered conductor.

When unlit and powered, the lamp turns on immediately (`0 gt`).

When lit and unpowered with no pending tick, the lamp schedules a turn-off tick `4 gt` (`2 rt`) later at priority `0`.
