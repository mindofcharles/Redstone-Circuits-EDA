/*
 * Internal definitions and shared structures for the native C17 tick engine.
 *
 * Shared across tick_engine.c, sim_queue.c, and sim_eval.c.
 */

#ifndef RSCEDA_SIM_INTERNAL_H
#define RSCEDA_SIM_INTERNAL_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define RED_EXPORT __declspec(dllexport)
#else
#define RED_EXPORT __attribute__((visibility("default")))
#endif

#define RED_ABI_VERSION 2
#define WHEEL_SLOTS 16
#define WHEEL_MASK 15
#define NUM_PRIOS 4

/* Node kind enum (must match rsceda.sim.native). */
enum {
    NODE_TORCH = 0,
    NODE_REPEATER = 1,
    NODE_COMPARATOR = 2,
    NODE_LAMP = 3,
    NODE_LEVER = 4,
    NODE_BUTTON = 5,
    NODE_REDSTONE_BLOCK = 6,
    NODE_SIGNAL_SOURCE = 7
};

/* Per-node bit flags. */
enum {
    FLAG_FACES_DIODE = 1 << 0,
    FLAG_COMP_SUBTRACT = 1 << 1
};

/* Return status codes for step_gt / run_until_stable. */
enum {
    SIM_OK = 0,
    SIM_ERR_TIMEOUT = 1,
    SIM_ERR_BURNOUT = 2,
    SIM_ERR_OOM = 3
};

/* 32-byte compact node descriptor (all static fields in one half cache line). */
typedef struct {
    int32_t in1_start;
    int32_t in1_end;
    int32_t in2_start;
    int32_t in2_end;
    int32_t dep_start;
    int32_t dep_end;
    int32_t param;        /* REPEATER: 2*delay; BUTTON: pulse_gt */
    uint8_t kind;
    uint8_t flags;
    int8_t comp_direct;   /* -1 if none, else 0..15 */
    int8_t comp_through;  /* -1 if none, else 0..15 */
} NodeMeta;

_Static_assert(sizeof(NodeMeta) == 32, "NodeMeta must stay 32 bytes (half cache line)");
_Static_assert((WHEEL_SLOTS & (WHEEL_SLOTS - 1)) == 0, "WHEEL_SLOTS must be a power of two");

typedef struct {
    int64_t target_gt;
    uint64_t seq;
    int32_t node_id;
    int8_t priority;
} TickEvent;

typedef struct {
    uint64_t seq;
    int32_t node_id;
} WheelEntry;

typedef struct {
    WheelEntry *data;
    int32_t head;
    int32_t len;
    int32_t cap;
} WheelBucket;

typedef struct {
    int64_t times[64];
    uint8_t head;
    uint8_t count;
} TorchRing;

typedef struct {
    int32_t node_id;
    int32_t toggles_in_window;
    int64_t game_tick;
} BurnoutRecord;

typedef struct {
    int32_t num_nodes;
    int64_t game_tick;
    uint64_t seq;
    uint8_t raise_on_burnout;
    uint8_t burnout_error;
    uint8_t oom_error;

    /* Compact static graph arrays. */
    NodeMeta *meta;
    uint32_t *in1_edges;  /* packed: (src << 4) | (weight & 15) */
    uint32_t *in2_edges;  /* packed: (src << 4) | (weight & 15) */
    int32_t *dep_dst;

    /* Dynamic component state (directly readable from Python via ctypes). */
    uint8_t *outputs;
    uint8_t *lamp_lit;
    uint8_t *locked;
    uint8_t *pending;

    /* O(1) 16-slot x 4-priority timing wheel for 1..15 gt delays. */
    WheelBucket wheel[WHEEL_SLOTS][NUM_PRIOS];
    uint16_t wheel_mask;
    int32_t wheel_count;

    /* Overflow binary min-heap for delays >= 16 gt (e.g. stone buttons). */
    TickEvent *heap;
    int32_t heap_size;
    int32_t heap_cap;

    /* Lazily allocated torch burnout sliding windows (60 gt). */
    int32_t *torch_ring_idx;
    TorchRing *rings;
    int32_t ring_count;
    int32_t ring_cap;

    /* Recorded burnout warnings. */
    BurnoutRecord *burnouts;
    int32_t burnout_count;
    int32_t burnout_cap;
} RedSim;

static inline int red_ctz16(uint32_t mask) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(mask);
#else
    int c = 0;
    while ((mask & 1u) == 0u) {
        mask >>= 1;
        c++;
    }
    return c;
#endif
}

static inline int red_event_less(const TickEvent *a, const TickEvent *b) {
    if (a->target_gt != b->target_gt) {
        return a->target_gt < b->target_gt;
    }
    if (a->priority != b->priority) {
        return a->priority < b->priority;
    }
    return a->seq < b->seq;
}

static inline uint8_t red_max_input(
    const uint8_t *outputs,
    const uint32_t *edges,
    int32_t start,
    int32_t end
) {
    int32_t best = 0;
    for (int32_t i = start; i < end; i++) {
        uint32_t e = edges[i];
        int32_t val = (int32_t)outputs[e >> 4] - (int32_t)(e & 15u);
        if (val > best) {
            best = val;
        }
    }
    return (uint8_t)best;
}

static inline uint8_t red_any_input(
    const uint8_t *outputs,
    const uint32_t *edges,
    int32_t start,
    int32_t end
) {
    for (int32_t i = start; i < end; i++) {
        uint32_t e = edges[i];
        if (outputs[e >> 4] > (e & 15u)) {
            return 1;
        }
    }
    return 0;
}

static inline int red_has_any_events(const RedSim *sim) {
    return sim->wheel_mask != 0 || sim->heap_size > 0;
}

static inline int64_t red_next_event_gt(const RedSim *sim) {
    int64_t best = 0;
    int have = 0;
    if (sim->wheel_mask != 0) {
        uint32_t shift = (uint32_t)(sim->game_tick & WHEEL_MASK);
        uint32_t m = (uint32_t)sim->wheel_mask;
        uint32_t rot = ((m >> shift) | (m << (WHEEL_SLOTS - shift))) & 0xFFFFu;
        best = sim->game_tick + (int64_t)red_ctz16(rot);
        have = 1;
    }
    if (sim->heap_size > 0) {
        int64_t hgt = sim->heap[0].target_gt;
        if (!have || hgt < best) {
            best = hgt;
        }
    }
    return best;
}

/* Queue & wheel scheduler (sim_queue.c). */
void red_schedule_node(RedSim *sim, int32_t nid, int32_t delay_gt, int8_t priority);
int32_t red_drain_current_tick(RedSim *sim, int64_t now);

/* Component evaluation & transitions (sim_eval.c). */
void red_evaluate_node_inputs(RedSim *sim, int32_t nid);
void red_notify_dependents(RedSim *sim, const NodeMeta *m);
void red_execute_tick_for(RedSim *sim, int32_t nid);

#endif /* RSCEDA_SIM_INTERNAL_H */
