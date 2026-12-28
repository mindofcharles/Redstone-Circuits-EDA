/*
 * Hierarchical timing wheel and overflow min-heap scheduler for RedSim.
 */

#include "sim_internal.h"

static int heap_push(RedSim *sim, int64_t target_gt, int8_t priority, int32_t node_id, uint64_t seq) {
    if (sim->heap_size >= sim->heap_cap) {
        int32_t new_cap = sim->heap_cap > 0 ? sim->heap_cap * 2 : 64;
        TickEvent *grown = (TickEvent *)realloc(sim->heap, (size_t)new_cap * sizeof(TickEvent));
        if (!grown) {
            sim->oom_error = 1;
            return 0;
        }
        sim->heap = grown;
        sim->heap_cap = new_cap;
    }

    TickEvent ev;
    ev.target_gt = target_gt;
    ev.seq = seq;
    ev.node_id = node_id;
    ev.priority = priority;

    int32_t idx = sim->heap_size++;
    TickEvent *heap = sim->heap;
    while (idx > 0) {
        int32_t parent = (idx - 1) >> 1;
        if (!red_event_less(&ev, &heap[parent])) {
            break;
        }
        heap[idx] = heap[parent];
        idx = parent;
    }
    heap[idx] = ev;
    return 1;
}

static inline TickEvent heap_pop(RedSim *sim) {
    TickEvent *heap = sim->heap;
    TickEvent top = heap[0];
    int32_t n = --sim->heap_size;
    if (n > 0) {
        TickEvent last = heap[n];
        int32_t idx = 0;
        while (1) {
            int32_t left = (idx << 1) + 1;
            if (left >= n) {
                break;
            }
            int32_t right = left + 1;
            int32_t smallest = (right < n && red_event_less(&heap[right], &heap[left])) ? right : left;
            if (!red_event_less(&heap[smallest], &last)) {
                break;
            }
            heap[idx] = heap[smallest];
            idx = smallest;
        }
        heap[idx] = last;
    }
    return top;
}

void red_schedule_node(RedSim *sim, int32_t nid, int32_t delay_gt, int8_t priority) {
    if (sim->pending[nid]) {
        return;
    }
    sim->pending[nid] = 1;
    uint64_t seq = ++sim->seq;
    int64_t target_gt = sim->game_tick + (int64_t)delay_gt;

    if (delay_gt >= 1 && delay_gt < WHEEL_SLOTS && priority >= -3 && priority <= 0) {
        int32_t slot = (int32_t)(target_gt & WHEEL_MASK);
        int32_t pidx = (int32_t)(priority + 3);
        WheelBucket *b = &sim->wheel[slot][pidx];
        if (b->len >= b->cap) {
            int32_t new_cap = b->cap > 0 ? b->cap * 2 : 64;
            WheelEntry *grown = (WheelEntry *)realloc(
                b->data, (size_t)new_cap * sizeof(WheelEntry)
            );
            if (!grown) {
                sim->oom_error = 1;
                return;
            }
            b->data = grown;
            b->cap = new_cap;
        }
        b->data[b->len].seq = seq;
        b->data[b->len].node_id = nid;
        b->len++;
        sim->wheel_mask |= (uint16_t)(1u << slot);
        sim->wheel_count++;
    } else {
        heap_push(sim, target_gt, priority, nid, seq);
    }
}

static inline void refresh_slot_mask(RedSim *sim, int32_t slot) {
    for (int32_t p = 0; p < NUM_PRIOS; p++) {
        if (sim->wheel[slot][p].head < sim->wheel[slot][p].len) {
            return;
        }
    }
    sim->wheel_mask &= (uint16_t)~(1u << slot);
}

int32_t red_drain_current_tick(RedSim *sim, int64_t now) {
    int32_t slot = (int32_t)(now & WHEEL_MASK);
    int slot_active = (sim->wheel_mask & (uint16_t)(1u << slot)) != 0;

    if (slot_active && sim->heap_size == 0) {
        /* Ultra-fast common path: zero overflow events, sequential scan per priority. */
        for (int32_t pidx = 0; pidx < NUM_PRIOS; pidx++) {
            WheelBucket *b = &sim->wheel[slot][pidx];
            while (b->head < b->len) {
                int32_t nid = b->data[b->head++].node_id;
                sim->wheel_count--;
                sim->pending[nid] = 0;
                red_execute_tick_for(sim, nid);
                if (sim->burnout_error) {
                    sim->burnout_error = 0;
                    refresh_slot_mask(sim, slot);
                    return SIM_ERR_BURNOUT;
                }
                if (sim->oom_error) {
                    return SIM_ERR_OOM;
                }
            }
            b->head = 0;
            b->len = 0;
        }
        sim->wheel_mask &= (uint16_t)~(1u << slot);
        return SIM_OK;
    }

    /* General path: merge wheel buckets and overflow heap by (priority, seq). */
    for (int32_t pidx = 0; pidx < NUM_PRIOS; pidx++) {
        int8_t prio = (int8_t)(pidx - 3);
        WheelBucket *b = &sim->wheel[slot][pidx];
        while (1) {
            int has_w = slot_active && (b->head < b->len);
            int has_h = (
                sim->heap_size > 0
                && sim->heap[0].target_gt <= now
                && sim->heap[0].priority == prio
            );
            if (!has_w && !has_h) {
                break;
            }
            int32_t nid;
            if (has_w && (!has_h || b->data[b->head].seq < sim->heap[0].seq)) {
                nid = b->data[b->head++].node_id;
                sim->wheel_count--;
            } else {
                TickEvent ev = heap_pop(sim);
                nid = ev.node_id;
            }
            sim->pending[nid] = 0;
            red_execute_tick_for(sim, nid);
            if (sim->burnout_error) {
                sim->burnout_error = 0;
                if (slot_active) {
                    refresh_slot_mask(sim, slot);
                }
                return SIM_ERR_BURNOUT;
            }
            if (sim->oom_error) {
                return SIM_ERR_OOM;
            }
        }
        if (slot_active) {
            b->head = 0;
            b->len = 0;
        }
    }
    if (slot_active) {
        sim->wheel_mask &= (uint16_t)~(1u << slot);
    }

    /* Drain any hypothetical non-standard priority overflow events at <= now. */
    while (sim->heap_size > 0 && sim->heap[0].target_gt <= now) {
        TickEvent ev = heap_pop(sim);
        sim->pending[ev.node_id] = 0;
        red_execute_tick_for(sim, ev.node_id);
        if (sim->burnout_error) {
            sim->burnout_error = 0;
            return SIM_ERR_BURNOUT;
        }
        if (sim->oom_error) {
            return SIM_ERR_OOM;
        }
    }
    return SIM_OK;
}
