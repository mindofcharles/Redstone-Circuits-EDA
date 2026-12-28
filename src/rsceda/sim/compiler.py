"""Static three-dimensional Redstone signal-graph compiler."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

from rsceda.sim.types import (
    ALL_DIRECTIONS,
    HORIZONTAL_DIRECTIONS,
    Block,
    BlockType,
    ComparatorMode,
    Direction,
    Vec3,
    WireSide,
)
from rsceda.sim.world import World


class InputPortKind(Enum):
    """Logical input port category on a compiled stateful Redstone node."""

    HOST = "host"
    REAR = "rear"
    SIDE = "side"
    LOCK = "lock"
    LAMP = "lamp"


@dataclass(frozen=True)
class WeightedEdge:
    """Directed signal-propagation edge between two compiled active nodes."""

    src: int
    dst: int
    port: InputPortKind
    weight: int  # Hop attenuation 0..14 (received power = max(0, src_out - weight)).


@dataclass
class CompiledNode:
    """Static metadata and adjacency tables for a single active Redstone component."""

    node_id: int
    pos: Vec3
    block: Block
    faces_diode: bool = False
    comparator_direct_level: int | None = None
    comparator_through_level: int | None = None
    # Incoming edges grouped by port kind: list of (src_node_id, weight).
    rear_inputs: list[tuple[int, int]] = field(default_factory=list)
    side_inputs: list[tuple[int, int]] = field(default_factory=list)
    lock_inputs: list[tuple[int, int]] = field(default_factory=list)
    host_inputs: list[tuple[int, int]] = field(default_factory=list)
    lamp_inputs: list[tuple[int, int]] = field(default_factory=list)
    # Outgoing dependent node IDs (deduplicated, deterministic order).
    dependents: list[int] = field(default_factory=list)


@dataclass
class CompiledCircuit:
    """Compiled static signal graph produced from a three-dimensional World."""

    world: World
    nodes: list[CompiledNode]
    pos_to_node: dict[Vec3, int]
    dust_connections: dict[Vec3, dict[Direction, WireSide]]
    # On-demand debug reconstruction maps: pos -> list of (src_node_id, weight).
    dust_feeders: dict[Vec3, list[tuple[int, int]]]
    conductor_strong_feeders: dict[Vec3, list[tuple[int, int]]]
    conductor_total_feeders: dict[Vec3, list[tuple[int, int]]]


def compile_world(world: World, *, validate: bool = True) -> CompiledCircuit:
    """Compile a static three-dimensional World into a weighted signal graph.

    The compiler evaluates exact Java Edition wire connectivity, upward-only
    transparent stepping, strong/weak solid-block conduction, and 0..14 wire
    attenuation once up front, collapsing dust chains into weighted edges.
    """
    if validate:
        world.validate()
    snapshot = world.copy()

    nodes: list[CompiledNode] = []
    pos_to_node: dict[Vec3, int] = {}

    active_items = [
        (pos, block) for pos, block in snapshot._blocks.items() if block.is_active_node
    ]
    active_items.sort(key=lambda item: item[0])

    for pos, block in active_items:
        node_id = len(nodes)
        faces_diode = False
        comp_direct: int | None = None
        comp_through: int | None = None

        if block.is_diode:
            assert block.facing is not None
            front = snapshot.get_block(pos.offset(block.facing))
            faces_diode = front.is_diode and front.facing is not block.facing

        if block.kind is BlockType.COMPARATOR:
            assert block.facing is not None
            rear_pos = pos.offset(block.facing.opposite)
            rear_block = snapshot.get_block(rear_pos)
            if rear_block.kind is BlockType.SIGNAL_SOURCE:
                comp_direct = rear_block.level
            elif rear_block.is_conductor:
                behind_pos = rear_pos.offset(block.facing.opposite)
                behind_block = snapshot.get_block(behind_pos)
                if behind_block.kind is BlockType.SIGNAL_SOURCE:
                    comp_through = behind_block.level

        nodes.append(
            CompiledNode(
                node_id=node_id,
                pos=pos,
                block=block,
                faces_diode=faces_diode,
                comparator_direct_level=comp_direct,
                comparator_through_level=comp_through,
            )
        )
        pos_to_node[pos] = node_id

    dust_connections = snapshot.compute_all_dust_connections()
    dust_targets: dict[Vec3, list[Vec3]] = {
        pos: snapshot.dust_signal_targets(pos) for pos in dust_connections
    }
    dust_weak_conductors: dict[Vec3, list[Vec3]] = {}
    for w_pos, conns in dust_connections.items():
        conds: list[Vec3] = []
        below = w_pos.down()
        if snapshot.get_block(below).is_conductor:
            conds.append(below)
        for direction in HORIZONTAL_DIRECTIONS:
            if conns[direction] is not WireSide.NONE:
                side_pos = w_pos.offset(direction)
                if snapshot.get_block(side_pos).is_conductor:
                    conds.append(side_pos)
        if conds:
            dust_weak_conductors[w_pos] = conds

    dust_feeders: dict[Vec3, list[tuple[int, int]]] = {
        pos: [] for pos in dust_connections
    }
    conductor_strong_feeders: dict[Vec3, list[tuple[int, int]]] = {}
    conductor_total_feeders: dict[Vec3, list[tuple[int, int]]] = {}

    # Track minimum weight per (src, dst, port) to keep the graph compact.
    best_edges: dict[tuple[int, int, InputPortKind], int] = {}

    def record_edge(src: int, dst: int, port: InputPortKind, weight: int) -> None:
        if weight > 14:
            return
        key = (src, dst, port)
        prev = best_edges.get(key)
        if prev is None or weight < prev:
            best_edges[key] = weight

    # Pre-index which target nodes listen to which blocks/dusts for O(1) lookup.
    torch_by_host: dict[Vec3, list[int]] = {}
    diode_rear_by_pos: dict[Vec3, list[int]] = {}
    comp_side_by_pos: dict[Vec3, list[int]] = {}
    lamp_by_neighbor_conductor: dict[Vec3, list[int]] = {}

    for node in nodes:
        block = node.block
        pos = node.pos
        if block.kind is BlockType.TORCH:
            assert block.attached is not None
            host_pos = pos.offset(block.attached)
            torch_by_host.setdefault(host_pos, []).append(node.node_id)
        elif block.kind is BlockType.REPEATER:
            assert block.facing is not None
            rear_pos = pos.offset(block.facing.opposite)
            diode_rear_by_pos.setdefault(rear_pos, []).append(node.node_id)
        elif block.kind is BlockType.COMPARATOR:
            assert block.facing is not None
            if node.comparator_direct_level is None:
                rear_pos = pos.offset(block.facing.opposite)
                diode_rear_by_pos.setdefault(rear_pos, []).append(node.node_id)
            for side_dir in (block.facing.left, block.facing.right):
                s_pos = pos.offset(side_dir)
                comp_side_by_pos.setdefault(s_pos, []).append(node.node_id)
        elif block.kind is BlockType.LAMP:
            # A lamp activates if itself (a conductor) or any adjacent conductor has total_power > 0.
            lamp_by_neighbor_conductor.setdefault(pos, []).append(node.node_id)
            for direction in ALL_DIRECTIONS:
                n_pos = pos.offset(direction)
                if snapshot.get_block(n_pos).is_conductor:
                    lamp_by_neighbor_conductor.setdefault(n_pos, []).append(node.node_id)

    # Emit edges from every signal-producing node u.
    for u_node in nodes:
        u = u_node.node_id
        u_pos = u_node.pos
        u_block = u_node.block
        u_kind = u_block.kind

        # LAMP and SIGNAL_SOURCE do not emit electrical Redstone wire signals.
        if u_kind in (BlockType.LAMP, BlockType.SIGNAL_SOURCE):
            continue

        # 1. Strong power injected into adjacent conductive blocks.
        strong_conductors: list[Vec3] = []
        if u_kind in (BlockType.REPEATER, BlockType.COMPARATOR):
            assert u_block.facing is not None
            target_pos = u_pos.offset(u_block.facing)
            if snapshot.get_block(target_pos).is_conductor:
                strong_conductors.append(target_pos)
        elif u_kind is BlockType.TORCH:
            above = u_pos.up()
            if snapshot.get_block(above).is_conductor:
                strong_conductors.append(above)
        elif u_kind in (BlockType.LEVER, BlockType.BUTTON):
            assert u_block.attached is not None
            host_pos = u_pos.offset(u_block.attached)
            if snapshot.get_block(host_pos).is_conductor:
                strong_conductors.append(host_pos)

        for c_pos in strong_conductors:
            conductor_strong_feeders.setdefault(c_pos, []).append((u, 0))

        # 2. Direct component-to-component edges (not going through dust or conductors).
        # Determine which directions u emits direct electrical signal toward.
        emit_dirs: list[Direction] = []
        if u_kind in (BlockType.REPEATER, BlockType.COMPARATOR):
            assert u_block.facing is not None
            emit_dirs = [u_block.facing]
        elif u_kind is BlockType.TORCH:
            emit_dirs = [d for d in ALL_DIRECTIONS if d is not u_block.attached]
        elif u_kind in (BlockType.LEVER, BlockType.BUTTON, BlockType.REDSTONE_BLOCK):
            emit_dirs = list(ALL_DIRECTIONS)

        for direction in emit_dirs:
            n_pos = u_pos.offset(direction)
            v = pos_to_node.get(n_pos)
            if v is None:
                continue
            v_node = nodes[v]
            v_block = v_node.block
            v_kind = v_block.kind

            if v_kind is BlockType.LAMP:
                record_edge(u, v, InputPortKind.LAMP, 0)
            elif v_kind is BlockType.REPEATER:
                assert v_block.facing is not None
                if direction is v_block.facing:
                    # u sits at v's rear and emits forward into v's rear.
                    record_edge(u, v, InputPortKind.REAR, 0)
                elif (
                    u_kind in (BlockType.REPEATER, BlockType.COMPARATOR)
                    and direction in (v_block.facing.left, v_block.facing.right)
                ):
                    # u is a diode pointing directly into v's locking side.
                    record_edge(u, v, InputPortKind.LOCK, 0)
            elif v_kind is BlockType.COMPARATOR:
                assert v_block.facing is not None
                if direction is v_block.facing and v_node.comparator_direct_level is None:
                    record_edge(u, v, InputPortKind.REAR, 0)
                elif (
                    u_kind in (BlockType.REPEATER, BlockType.COMPARATOR, BlockType.REDSTONE_BLOCK)
                    and direction in (v_block.facing.left, v_block.facing.right)
                ):
                    record_edge(u, v, InputPortKind.SIDE, 0)
            elif v_kind is BlockType.TORCH:
                # Only possible if a floor torch sits directly on a REDSTONE_BLOCK.
                if u_kind is BlockType.REDSTONE_BLOCK and v_block.attached is direction.opposite:
                    record_edge(u, v, InputPortKind.HOST, 0)

        # 3. Seed dust blocks at distance 0 from u and from u's strong conductors.
        dust_dist: dict[Vec3, int] = {}
        queue: deque[Vec3] = deque()

        def seed_dust(d_pos: Vec3) -> None:
            if d_pos in dust_connections and d_pos not in dust_dist:
                dust_dist[d_pos] = 0
                queue.append(d_pos)

        for direction in emit_dirs:
            seed_dust(u_pos.offset(direction))
        for c_pos in strong_conductors:
            for direction in ALL_DIRECTIONS:
                seed_dust(c_pos.offset(direction))

        # Bounded BFS through static dust network up to hop distance 14.
        while queue:
            cur = queue.popleft()
            dist = dust_dist[cur]
            if dist >= 14:
                continue
            next_dist = dist + 1
            for nxt in dust_targets[cur]:
                if nxt not in dust_dist:
                    dust_dist[nxt] = next_dist
                    queue.append(nxt)

        # 4. Compute total_power conductors powered by u (strong at 0, weak via dust).
        total_conductors: dict[Vec3, int] = {c_pos: 0 for c_pos in strong_conductors}

        for w_pos, dist in dust_dist.items():
            dust_feeders[w_pos].append((u, dist))

            # Direct dust -> diode rear / comparator side edges.
            for v in diode_rear_by_pos.get(w_pos, ()):
                record_edge(u, v, InputPortKind.REAR, dist)
            for v in comp_side_by_pos.get(w_pos, ()):
                record_edge(u, v, InputPortKind.SIDE, dist)

            # Weakly powered conductors beneath or horizontally pointed to by dust w_pos.
            for c_pos in dust_weak_conductors.get(w_pos, ()):
                prev = total_conductors.get(c_pos)
                if prev is None or dist < prev:
                    total_conductors[c_pos] = dist

        # 5. Emit conductor -> component edges for all conductors powered by u.
        for c_pos, dist in total_conductors.items():
            conductor_total_feeders.setdefault(c_pos, []).append((u, dist))
            for v in torch_by_host.get(c_pos, ()):
                record_edge(u, v, InputPortKind.HOST, dist)
            for v in diode_rear_by_pos.get(c_pos, ()):
                record_edge(u, v, InputPortKind.REAR, dist)
            for v in lamp_by_neighbor_conductor.get(c_pos, ()):
                record_edge(u, v, InputPortKind.LAMP, dist)

    # Populate node adjacency lists in deterministic order.
    dependents_sets: list[set[int]] = [set() for _ in range(len(nodes))]
    for (src, dst, port), weight in sorted(
        best_edges.items(), key=lambda item: (item[0][0], item[0][1], item[0][2].value)
    ):
        dst_node = nodes[dst]
        if port is InputPortKind.REAR:
            dst_node.rear_inputs.append((src, weight))
        elif port is InputPortKind.SIDE:
            dst_node.side_inputs.append((src, weight))
        elif port is InputPortKind.LOCK:
            dst_node.lock_inputs.append((src, weight))
        elif port is InputPortKind.HOST:
            dst_node.host_inputs.append((src, weight))
        elif port is InputPortKind.LAMP:
            dst_node.lamp_inputs.append((src, weight))
        dependents_sets[src].add(dst)

    for node_id, dep_set in enumerate(dependents_sets):
        nodes[node_id].dependents = sorted(dep_set)

    return CompiledCircuit(
        world=snapshot,
        nodes=nodes,
        pos_to_node=pos_to_node,
        dust_connections=dust_connections,
        dust_feeders=dust_feeders,
        conductor_strong_feeders=conductor_strong_feeders,
        conductor_total_feeders=conductor_total_feeders,
    )
