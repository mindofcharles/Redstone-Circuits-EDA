/*
 * Public C17 ABI entry points and lifecycle management for RedSim.
 */

#include "sim_internal.h"

RED_EXPORT int32_t red_sim_abi_version(void) {
    return RED_ABI_VERSION;
}

RED_EXPORT void red_sim_destroy(RedSim *sim) {
    if (!sim) {
        return;
    }
    free(sim->meta);
    free(sim->in1_edges);
    free(sim->in2_edges);
    free(sim->dep_dst);
    free(sim->outputs);
    free(sim->lamp_lit);
    free(sim->locked);
    free(sim->pending);
    for (int32_t s = 0; s < WHEEL_SLOTS; s++) {
        for (int32_t p = 0; p < NUM_PRIOS; p++) {
            free(sim->wheel[s][p].data);
        }
    }
    free(sim->heap);
    free(sim->torch_ring_idx);
    free(sim->rings);
    free(sim->burnouts);
    free(sim);
}

RED_EXPORT RedSim *red_sim_create(
    int32_t num_nodes,
    const uint8_t *kind,
    const uint8_t *flags,
    const int32_t *param,
    const int8_t *comp_direct,
    const int8_t *comp_through,
    const uint8_t *init_outputs,
    int32_t num_in1,
    const int32_t *in1_off,
    const int32_t *in1_src,
    const uint8_t *in1_w,
    int32_t num_in2,
    const int32_t *in2_off,
    const int32_t *in2_src,
    const uint8_t *in2_w,
    int32_t num_dep,
    const int32_t *dep_off,
    const int32_t *dep_dst,
    uint8_t raise_on_burnout
) {
    RedSim *sim = (RedSim *)calloc(1, sizeof(RedSim));
    if (!sim) {
        return NULL;
    }

    sim->num_nodes = num_nodes;
    sim->raise_on_burnout = raise_on_burnout ? 1 : 0;

    size_t n = (size_t)(num_nodes > 0 ? num_nodes : 0);
    sim->meta = (NodeMeta *)malloc((n > 0 ? n : 1) * sizeof(NodeMeta));
    sim->in1_edges = (uint32_t *)malloc((num_in1 > 0 ? (size_t)num_in1 : 1) * sizeof(uint32_t));
    sim->in2_edges = (uint32_t *)malloc((num_in2 > 0 ? (size_t)num_in2 : 1) * sizeof(uint32_t));
    sim->dep_dst = (int32_t *)malloc((num_dep > 0 ? (size_t)num_dep : 1) * sizeof(int32_t));

    sim->outputs = (uint8_t *)malloc((n > 0 ? n : 1) * sizeof(uint8_t));
    sim->lamp_lit = (uint8_t *)calloc(n > 0 ? n : 1, sizeof(uint8_t));
    sim->locked = (uint8_t *)calloc(n > 0 ? n : 1, sizeof(uint8_t));
    sim->pending = (uint8_t *)calloc(n > 0 ? n : 1, sizeof(uint8_t));
    sim->torch_ring_idx = (int32_t *)malloc((n > 0 ? n : 1) * sizeof(int32_t));

    if (
        !sim->meta || !sim->in1_edges || !sim->in2_edges || !sim->dep_dst
        || !sim->outputs || !sim->lamp_lit || !sim->locked || !sim->pending
        || !sim->torch_ring_idx
    ) {
        red_sim_destroy(sim);
        return NULL;
    }

    for (int32_t i = 0; i < num_nodes; i++) {
        NodeMeta *m = &sim->meta[i];
        m->in1_start = in1_off[i];
        m->in1_end = in1_off[i + 1];
        m->in2_start = in2_off[i];
        m->in2_end = in2_off[i + 1];
        m->dep_start = dep_off[i];
        m->dep_end = dep_off[i + 1];
        m->param = param[i];
        m->kind = kind[i];
        m->flags = flags[i];
        m->comp_direct = comp_direct[i];
        m->comp_through = comp_through[i];
        sim->outputs[i] = init_outputs[i];
        sim->torch_ring_idx[i] = -1;
    }

    for (int32_t i = 0; i < num_in1; i++) {
        sim->in1_edges[i] = ((uint32_t)in1_src[i] << 4) | ((uint32_t)in1_w[i] & 15u);
    }
    for (int32_t i = 0; i < num_in2; i++) {
        sim->in2_edges[i] = ((uint32_t)in2_src[i] << 4) | ((uint32_t)in2_w[i] & 15u);
    }
    if (num_dep > 0 && dep_dst != NULL) {
        memcpy(sim->dep_dst, dep_dst, (size_t)num_dep * sizeof(int32_t));
    }

    /* Evaluate initial inputs in exact deterministic node_id order. */
    for (int32_t i = 0; i < num_nodes; i++) {
        red_evaluate_node_inputs(sim, i);
    }
    if (sim->oom_error) {
        red_sim_destroy(sim);
        return NULL;
    }
    return sim;
}

RED_EXPORT void red_sim_set_lever(RedSim *sim, int32_t nid, uint8_t powered) {
    uint8_t new_val = powered ? 15 : 0;
    if (sim->outputs[nid] == new_val) {
        return;
    }
    sim->outputs[nid] = new_val;
    red_notify_dependents(sim, &sim->meta[nid]);
}

RED_EXPORT void red_sim_press_button(RedSim *sim, int32_t nid) {
    if (sim->outputs[nid] > 0) {
        return;
    }
    sim->outputs[nid] = 15;
    red_schedule_node(sim, nid, sim->meta[nid].param, 0);
    red_notify_dependents(sim, &sim->meta[nid]);
}

RED_EXPORT int32_t red_sim_step_gt(RedSim *sim, int64_t count) {
    if (count <= 0) {
        return SIM_OK;
    }
    int64_t end_gt = sim->game_tick + count;
    while (sim->game_tick < end_gt) {
        if (!red_has_any_events(sim)) {
            sim->game_tick = end_gt;
            break;
        }
        int64_t next_gt = red_next_event_gt(sim);
        if (next_gt > end_gt) {
            sim->game_tick = end_gt;
            break;
        }
        if (next_gt > sim->game_tick) {
            sim->game_tick = next_gt;
        } else {
            sim->game_tick++;
        }
        int32_t status = red_drain_current_tick(sim, sim->game_tick);
        if (status != SIM_OK) {
            return status;
        }
    }
    return SIM_OK;
}

RED_EXPORT int32_t red_sim_run_until_stable(
    RedSim *sim,
    int64_t max_gt,
    int64_t *out_elapsed
) {
    if (!red_has_any_events(sim)) {
        if (out_elapsed) {
            *out_elapsed = 0;
        }
        return SIM_OK;
    }
    int64_t start_gt = sim->game_tick;
    int64_t limit_gt = start_gt + max_gt;

    while (red_has_any_events(sim)) {
        int64_t next_gt = red_next_event_gt(sim);
        if (next_gt > limit_gt) {
            sim->game_tick = limit_gt;
            if (out_elapsed) {
                *out_elapsed = max_gt;
            }
            return SIM_ERR_TIMEOUT;
        }
        sim->game_tick = next_gt;
        int32_t status = red_drain_current_tick(sim, next_gt);
        if (status != SIM_OK) {
            if (out_elapsed) {
                *out_elapsed = sim->game_tick - start_gt;
            }
            return status;
        }
    }

    if (out_elapsed) {
        *out_elapsed = sim->game_tick - start_gt;
    }
    return SIM_OK;
}

RED_EXPORT int64_t red_sim_game_tick(const RedSim *sim) {
    return sim->game_tick;
}

RED_EXPORT int32_t red_sim_pending_count(const RedSim *sim) {
    return sim->wheel_count + sim->heap_size;
}

RED_EXPORT const uint8_t *red_sim_outputs_ptr(const RedSim *sim) {
    return sim->outputs;
}

RED_EXPORT const uint8_t *red_sim_lamp_lit_ptr(const RedSim *sim) {
    return sim->lamp_lit;
}

RED_EXPORT const uint8_t *red_sim_locked_ptr(const RedSim *sim) {
    return sim->locked;
}

RED_EXPORT int32_t red_sim_burnout_count(const RedSim *sim) {
    return sim->burnout_count;
}

RED_EXPORT int32_t red_sim_get_burnout(
    const RedSim *sim,
    int32_t index,
    int32_t *out_node_id,
    int64_t *out_game_tick,
    int32_t *out_toggles
) {
    if (index < 0 || index >= sim->burnout_count) {
        return 0;
    }
    const BurnoutRecord *rec = &sim->burnouts[index];
    *out_node_id = rec->node_id;
    *out_game_tick = rec->game_tick;
    *out_toggles = rec->toggles_in_window;
    return 1;
}
