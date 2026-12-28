/*
 * Component input evaluation, state transitions, and torch burnout tracking.
 */

#include "sim_internal.h"

static inline int8_t repeater_priority(const RedSim *sim, const NodeMeta *m, int32_t nid) {
    if (m->flags & FLAG_FACES_DIODE) {
        return -3;
    }
    if (sim->outputs[nid] > 0) {
        return -2;
    }
    return -1;
}

static inline uint8_t comparator_target(const RedSim *sim, const NodeMeta *m) {
    int32_t rear_sig;
    if (m->comp_direct >= 0) {
        rear_sig = m->comp_direct;
    } else {
        rear_sig = (int32_t)red_max_input(sim->outputs, sim->in1_edges, m->in1_start, m->in1_end);
        if (rear_sig < 15 && m->comp_through >= 0) {
            rear_sig = m->comp_through;
        }
    }

    int32_t side_sig = (int32_t)red_max_input(sim->outputs, sim->in2_edges, m->in2_start, m->in2_end);
    if (m->flags & FLAG_COMP_SUBTRACT) {
        int32_t diff = rear_sig - side_sig;
        return (uint8_t)(diff > 0 ? diff : 0);
    }
    return (uint8_t)(rear_sig >= side_sig ? rear_sig : 0);
}

void red_evaluate_node_inputs(RedSim *sim, int32_t nid) {
    const NodeMeta *m = &sim->meta[nid];
    uint8_t k = m->kind;
    if (k == NODE_REPEATER) {
        uint8_t is_locked = 0;
        if (m->in2_start < m->in2_end) {
            is_locked = red_any_input(sim->outputs, sim->in2_edges, m->in2_start, m->in2_end);
            sim->locked[nid] = is_locked;
        }
        if (!is_locked) {
            uint8_t should_on = red_any_input(sim->outputs, sim->in1_edges, m->in1_start, m->in1_end);
            uint8_t powered = sim->outputs[nid] > 0;
            if (should_on != powered) {
                red_schedule_node(sim, nid, m->param, repeater_priority(sim, m, nid));
            }
        }
    } else if (k == NODE_TORCH) {
        uint8_t host_powered = red_any_input(sim->outputs, sim->in1_edges, m->in1_start, m->in1_end);
        uint8_t lit = sim->outputs[nid] > 0;
        if (lit == host_powered) {
            red_schedule_node(sim, nid, 2, 0);
        }
    } else if (k == NODE_COMPARATOR) {
        uint8_t target = comparator_target(sim, m);
        if (target != sim->outputs[nid]) {
            int8_t prio = (m->flags & FLAG_FACES_DIODE) ? -2 : -1;
            red_schedule_node(sim, nid, 2, prio);
        }
    } else if (k == NODE_LAMP) {
        uint8_t powered = red_any_input(sim->outputs, sim->in1_edges, m->in1_start, m->in1_end);
        if (!sim->lamp_lit[nid] && powered) {
            sim->lamp_lit[nid] = 1;
        } else if (sim->lamp_lit[nid] && !powered) {
            red_schedule_node(sim, nid, 4, 0);
        }
    }
}

void red_notify_dependents(RedSim *sim, const NodeMeta *m) {
    const int32_t *dst = sim->dep_dst;
    int32_t end = m->dep_end;
    for (int32_t i = m->dep_start; i < end; i++) {
        red_evaluate_node_inputs(sim, dst[i]);
    }
}

static void record_torch_toggle(RedSim *sim, int32_t nid) {
    int32_t ridx = sim->torch_ring_idx[nid];
    if (ridx < 0) {
        if (sim->ring_count >= sim->ring_cap) {
            int32_t new_cap = sim->ring_cap > 0 ? sim->ring_cap * 2 : 64;
            TorchRing *grown = (TorchRing *)realloc(
                sim->rings, (size_t)new_cap * sizeof(TorchRing)
            );
            if (!grown) {
                sim->oom_error = 1;
                return;
            }
            sim->rings = grown;
            sim->ring_cap = new_cap;
        }
        ridx = sim->ring_count++;
        sim->torch_ring_idx[nid] = ridx;
        sim->rings[ridx].head = 0;
        sim->rings[ridx].count = 0;
    }

    TorchRing *ring = &sim->rings[ridx];
    int64_t now = sim->game_tick;
    int64_t cutoff = now - 60;
    while (ring->count > 0 && ring->times[ring->head] <= cutoff) {
        ring->head = (uint8_t)((ring->head + 1) & 63);
        ring->count--;
    }

    if (ring->count == 64) {
        ring->head = (uint8_t)((ring->head + 1) & 63);
        ring->count--;
    }
    uint8_t tail = (uint8_t)((ring->head + ring->count) & 63);
    ring->times[tail] = now;
    ring->count++;

    if (ring->count >= 8) {
        if (sim->burnout_count >= sim->burnout_cap) {
            int32_t new_cap = sim->burnout_cap > 0 ? sim->burnout_cap * 2 : 16;
            BurnoutRecord *grown = (BurnoutRecord *)realloc(
                sim->burnouts, (size_t)new_cap * sizeof(BurnoutRecord)
            );
            if (!grown) {
                sim->oom_error = 1;
                return;
            }
            sim->burnouts = grown;
            sim->burnout_cap = new_cap;
        }
        BurnoutRecord *rec = &sim->burnouts[sim->burnout_count++];
        rec->node_id = nid;
        rec->toggles_in_window = (int32_t)ring->count;
        rec->game_tick = now;

        if (sim->raise_on_burnout) {
            sim->burnout_error = 1;
        }
    }
}

void red_execute_tick_for(RedSim *sim, int32_t nid) {
    const NodeMeta *m = &sim->meta[nid];
    uint8_t k = m->kind;
    uint8_t changed = 0;

    if (k == NODE_REPEATER) {
        uint8_t is_locked = 0;
        if (m->in2_start < m->in2_end) {
            is_locked = red_any_input(sim->outputs, sim->in2_edges, m->in2_start, m->in2_end);
            sim->locked[nid] = is_locked;
        }
        if (!is_locked) {
            uint8_t should_on = red_any_input(sim->outputs, sim->in1_edges, m->in1_start, m->in1_end);
            if (sim->outputs[nid] > 0) {
                if (!should_on) {
                    sim->outputs[nid] = 0;
                    changed = 1;
                }
            } else {
                sim->outputs[nid] = 15;
                changed = 1;
                if (!should_on) {
                    red_schedule_node(sim, nid, m->param, repeater_priority(sim, m, nid));
                }
            }
        }
    } else if (k == NODE_TORCH) {
        uint8_t host_powered = red_any_input(sim->outputs, sim->in1_edges, m->in1_start, m->in1_end);
        uint8_t lit = sim->outputs[nid] > 0;
        if (lit && host_powered) {
            sim->outputs[nid] = 0;
            record_torch_toggle(sim, nid);
            if (sim->burnout_error || sim->oom_error) {
                return;
            }
            changed = 1;
        } else if (!lit && !host_powered) {
            sim->outputs[nid] = 15;
            record_torch_toggle(sim, nid);
            if (sim->burnout_error || sim->oom_error) {
                return;
            }
            changed = 1;
        }
    } else if (k == NODE_COMPARATOR) {
        uint8_t target = comparator_target(sim, m);
        if (target != sim->outputs[nid]) {
            sim->outputs[nid] = target;
            changed = 1;
        }
    } else if (k == NODE_LAMP) {
        if (
            sim->lamp_lit[nid]
            && !red_any_input(sim->outputs, sim->in1_edges, m->in1_start, m->in1_end)
        ) {
            sim->lamp_lit[nid] = 0;
        }
    } else if (k == NODE_BUTTON) {
        if (sim->outputs[nid] > 0) {
            sim->outputs[nid] = 0;
            changed = 1;
        }
    }

    if (changed) {
        red_notify_dependents(sim, m);
    }
}
