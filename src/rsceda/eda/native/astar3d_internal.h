/*
 * Internal definitions and shared structures for the native C17 3D A* router.
 *
 * Shared across astar3d.c, astar3d_heap.c, and astar3d_rules.c.
 */

#ifndef RSCEDA_EDA_ASTAR3D_INTERNAL_H
#define RSCEDA_EDA_ASTAR3D_INTERNAL_H

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define EDA_EXPORT __declspec(dllexport)
#else
#define EDA_EXPORT __attribute__((visibility("default")))
#endif

#define EDA_ROUTER_ABI_VERSION 3
#define EDA_MAX_AXIS_DIM 32767

/* Block type encodings (bit index in hard_ok bitmask and atom btype). */
enum {
    BT_GLASS = 0,
    BT_DUST  = 1,
    BT_REP_N = 2,
    BT_REP_E = 3,
    BT_REP_S = 4,
    BT_REP_W = 5,
    BT_SOLID = 6,
    BT_TORCH = 7
};

/* A* search state modes. */
enum {
    MODE_DUST       = 0,
    MODE_REP_N      = 1,
    MODE_REP_E      = 2,
    MODE_REP_S      = 3,
    MODE_REP_W      = 4,
    MODE_SOLID      = 5,
    MODE_WEAK_SOLID = 6
};

/* Per-voxel live routed-net counter layout (stride = 9 bytes per voxel). */
enum {
    RC_OCC          = 0,
    RC_DUST         = 1,
    RC_REP_N        = 2,
    RC_REP_E        = 3,
    RC_REP_S        = 4,
    RC_REP_W        = 5,
    RC_SOLID_TAG    = 6,
    RC_TORCH        = 7,
    RC_NO_SOLID_CUT = 8,
    RC_STRIDE       = 9
};

/* Atom flags. */
enum {
    ATOM_TAGGED = 1 << 0,
    ATOM_DIAG   = 1 << 1
};

extern const int EDA_DX[4];
extern const int EDA_DZ[4];
extern const int EDA_OPP[4];
extern const int EDA_CW[4];
extern const int EDA_CCW[4];

typedef struct {
    int32_t v;
    int16_t x;
    int16_t y;
    int16_t z;
    uint8_t btype;
    uint8_t flags;
} AtomRec;

typedef struct {
    int32_t parent;
    int32_t atom_off;
    float g;
    int16_t x;
    int16_t y;
    int16_t z;
    int16_t seg;
    uint8_t atom_cnt;
    uint8_t mode;
    uint8_t power;
    uint8_t pad;
} NodeRec;

typedef struct {
    float f;
    float g;
    int32_t node_id;
} HeapItem;

typedef struct {
    int32_t W;
    int32_t H;
    int32_t D;
    int32_t N;

    /* O(1)-resettable Pareto tables: 21 slots per voxel (15 dust powers + 6 modes). */
    float *best_g;
    uint32_t *best_gen;
    uint32_t gen;

    /* O(1) generation-stamped ancestor path buffers (stamped once per heap_pop). */
    uint32_t *anc_gen;
    uint8_t *anc_btype;
    uint16_t *anc_step;
    uint32_t cur_anc_gen;

    /* Dynamic pools reused across calls. */
    NodeRec *nodes;
    int32_t node_cap;
    AtomRec *atoms;
    int32_t atom_cap;
    HeapItem *heap;
    int32_t heap_cap;
} AStarCtx;

static inline int32_t eda_vidx(int32_t x, int32_t y, int32_t z, int32_t H, int32_t D) {
    return (x * H + y) * D + z;
}

static inline int eda_in_bounds(int32_t x, int32_t y, int32_t z, int32_t W, int32_t H, int32_t D) {
    return (uint32_t)x < (uint32_t)W && (uint32_t)y < (uint32_t)H && (uint32_t)z < (uint32_t)D;
}

static inline AtomRec eda_make_atom(int32_t v, int32_t x, int32_t y, int32_t z, uint8_t bt, uint8_t fl) {
    AtomRec rec;
    rec.v = v;
    rec.x = (int16_t)x;
    rec.y = (int16_t)y;
    rec.z = (int16_t)z;
    rec.btype = bt;
    rec.flags = fl;
    return rec;
}

static inline uint8_t eda_mode_to_btype(uint8_t mode) {
    if (mode == MODE_DUST) return BT_DUST;
    if (mode >= MODE_REP_N && mode <= MODE_REP_W) return (uint8_t)(BT_REP_N + (mode - MODE_REP_N));
    return BT_SOLID;
}

static inline int32_t eda_pareto_slot(int32_t v, int mode, int power) {
    if (mode == MODE_DUST) {
        return v * 21 + (power - 1);
    }
    return v * 21 + 14 + mode;
}

static inline int eda_is_dominated(const AStarCtx *ctx, int32_t v, int mode, int power, float g) {
    uint32_t gen = ctx->gen;
    if (mode == MODE_DUST) {
        int32_t base = v * 21;
        for (int p = power - 1; p < 15; ++p) {
            if (ctx->best_gen[base + p] == gen && ctx->best_g[base + p] <= g + 1e-5f) {
                return 1;
            }
        }
        return 0;
    }
    int32_t slot = v * 21 + 14 + mode;
    return ctx->best_gen[slot] == gen && ctx->best_g[slot] <= g + 1e-5f;
}

static inline int eda_is_strictly_dominated(const AStarCtx *ctx, int32_t v, int mode, int power, float g) {
    uint32_t gen = ctx->gen;
    if (mode == MODE_DUST) {
        int32_t base = v * 21;
        for (int p = power - 1; p < 15; ++p) {
            if (ctx->best_gen[base + p] == gen && ctx->best_g[base + p] < g - 1e-5f) {
                return 1;
            }
        }
        return 0;
    }
    int32_t slot = v * 21 + 14 + mode;
    return ctx->best_gen[slot] == gen && ctx->best_g[slot] < g - 1e-5f;
}

static inline void eda_record_pareto(AStarCtx *ctx, int32_t v, int mode, int power, float g) {
    int32_t slot = eda_pareto_slot(v, mode, power);
    ctx->best_gen[slot] = ctx->gen;
    ctx->best_g[slot] = g;
}

/* Pool, heap, ancestor stamp, and path materialization (astar3d_heap.c). */
int eda_ensure_node_cap(AStarCtx *ctx, int32_t need);
int eda_ensure_atom_cap(AStarCtx *ctx, int32_t need);
int eda_heap_push(AStarCtx *ctx, int32_t *heap_len, float f, float g, int32_t node_id);
HeapItem eda_heap_pop(AStarCtx *ctx, int32_t *heap_len);
void eda_stamp_ancestor_path(AStarCtx *ctx, int32_t cur_id);
int32_t eda_write_result_path(
    const AStarCtx *ctx,
    int32_t goal_id,
    int32_t max_out_nodes,
    int32_t *out_nodes,
    int32_t *out_atom_counts,
    int32_t max_out_atoms,
    int32_t *out_atoms
);

/* Physics legality, soft congestion cost, and self-conflict checks (astar3d_rules.c). */
float eda_voxel_soft_penalty(
    int32_t x, int32_t y, int32_t z, int32_t v,
    uint8_t btype,
    int32_t W, int32_t H, int32_t D,
    const uint8_t *hard_ok,
    const uint8_t *r_cnt,
    const float *history,
    const float *fb_pen,
    float pres_weight
);

int eda_own_conflict(
    int32_t x, int32_t y, int32_t z, int32_t v,
    uint8_t btype, int16_t cur_seg, int32_t prev_v,
    int32_t W, int32_t H, int32_t D,
    const uint8_t *own_block,
    const int16_t *own_seg,
    const uint8_t *own_no_solid,
    const uint8_t *other_sink_rep
);

int eda_path_self_conflict_o1(
    const AStarCtx *ctx,
    int32_t cur_down_v,
    const AtomRec *new_atoms,
    int new_cnt,
    int32_t clear_ceiling_v,
    int32_t W,
    int32_t H,
    int32_t D,
    const uint8_t *fixed_solid,
    const uint8_t *r_cnt,
    const uint8_t *own_block
);

#endif /* RSCEDA_EDA_ASTAR3D_INTERNAL_H */
