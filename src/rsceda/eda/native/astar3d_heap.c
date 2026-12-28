/*
 * Dynamic pools, binary min-heap, ancestor path stamping, and result decode
 * for the native C17 3D A* router.
 */

#include "astar3d_internal.h"

int eda_ensure_node_cap(AStarCtx *ctx, int32_t need) {
    if (need <= ctx->node_cap) return 1;
    int32_t ncap = ctx->node_cap * 2;
    while (ncap < need) ncap *= 2;
    NodeRec *p = (NodeRec *)realloc(ctx->nodes, (size_t)ncap * sizeof(NodeRec));
    if (!p) return 0;
    ctx->nodes = p;
    ctx->node_cap = ncap;
    return 1;
}

int eda_ensure_atom_cap(AStarCtx *ctx, int32_t need) {
    if (need <= ctx->atom_cap) return 1;
    int32_t ncap = ctx->atom_cap * 2;
    while (ncap < need) ncap *= 2;
    AtomRec *p = (AtomRec *)realloc(ctx->atoms, (size_t)ncap * sizeof(AtomRec));
    if (!p) return 0;
    ctx->atoms = p;
    ctx->atom_cap = ncap;
    return 1;
}

int eda_heap_push(AStarCtx *ctx, int32_t *heap_len, float f, float g, int32_t node_id) {
    int32_t n = *heap_len;
    if (n + 1 > ctx->heap_cap) {
        int32_t ncap = ctx->heap_cap * 2;
        HeapItem *p = (HeapItem *)realloc(ctx->heap, (size_t)ncap * sizeof(HeapItem));
        if (!p) return 0;
        ctx->heap = p;
        ctx->heap_cap = ncap;
    }
    HeapItem *h = ctx->heap;
    int32_t i = n;
    *heap_len = n + 1;
    while (i > 0) {
        int32_t parent = (i - 1) >> 1;
        if (h[parent].f < f || (h[parent].f == f && h[parent].node_id < node_id)) {
            break;
        }
        h[i] = h[parent];
        i = parent;
    }
    h[i].f = f;
    h[i].g = g;
    h[i].node_id = node_id;
    return 1;
}

HeapItem eda_heap_pop(AStarCtx *ctx, int32_t *heap_len) {
    HeapItem *h = ctx->heap;
    HeapItem top = h[0];
    int32_t n = *heap_len - 1;
    *heap_len = n;
    if (n > 0) {
        HeapItem last = h[n];
        int32_t i = 0;
        while (1) {
            int32_t l = (i << 1) + 1;
            if (l >= n) break;
            int32_t r = l + 1;
            int32_t best = l;
            if (r < n && (h[r].f < h[l].f || (h[r].f == h[l].f && h[r].node_id < h[l].node_id))) {
                best = r;
            }
            if (last.f < h[best].f || (last.f == h[best].f && last.node_id < h[best].node_id)) {
                break;
            }
            h[i] = h[best];
            i = best;
        }
        h[i] = last;
    }
    return top;
}

/* Stamp cur_id's ancestor chain once per heap_pop so every TRY_PUSH checks in O(1). */
void eda_stamp_ancestor_path(AStarCtx *ctx, int32_t cur_id) {
    ctx->cur_anc_gen++;
    if (ctx->cur_anc_gen == 0) {
        memset(ctx->anc_gen, 0, (size_t)ctx->N * sizeof(uint32_t));
        ctx->cur_anc_gen = 1;
    }
    uint32_t g = ctx->cur_anc_gen;
    uint32_t *agen = ctx->anc_gen;
    uint8_t *abt = ctx->anc_btype;
    uint16_t *astep = ctx->anc_step;
    int32_t H = ctx->H, D = ctx->D;

    int32_t anc = cur_id;
    uint32_t step_back = 0;
    while (anc >= 0) {
        const NodeRec *nr = &ctx->nodes[anc];
        uint16_t sb = (uint16_t)(step_back > 65535u ? 65535u : step_back);
        const AtomRec *aa = ctx->atoms + nr->atom_off;
        int acnt = nr->atom_cnt;
        for (int j = 0; j < acnt; ++j) {
            int32_t ov = aa[j].v;
            uint8_t ob = aa[j].btype;
            if (agen[ov] != g) {
                agen[ov] = g;
                abt[ov] = ob;
                astep[ov] = sb;
            } else {
                if (ob != BT_GLASS) {
                    abt[ov] = ob;
                    if (sb > astep[ov]) astep[ov] = sb;
                } else if (abt[ov] == BT_GLASS) {
                    if (sb > astep[ov]) astep[ov] = sb;
                }
            }
        }
        /* Also stamp branch root voxel (which has atom_cnt == 0 in NodeRec). */
        if (step_back >= 1 && nr->parent < 0) {
            int32_t rv = eda_vidx(nr->x, nr->y, nr->z, H, D);
            uint8_t rbt = eda_mode_to_btype(nr->mode);
            if (agen[rv] != g) {
                agen[rv] = g;
                abt[rv] = rbt;
                astep[rv] = sb;
            } else {
                abt[rv] = rbt;
                if (sb > astep[rv]) astep[rv] = sb;
            }
        }
        anc = nr->parent;
        step_back++;
    }
}

int32_t eda_write_result_path(
    const AStarCtx *ctx,
    int32_t goal_id,
    int32_t max_out_nodes,
    int32_t *out_nodes,
    int32_t *out_atom_counts,
    int32_t max_out_atoms,
    int32_t *out_atoms
) {
    int32_t plen = 0;
    int32_t total_atoms = 0;
    for (int32_t cur = goal_id; cur >= 0; cur = ctx->nodes[cur].parent) {
        plen++;
        total_atoms += ctx->nodes[cur].atom_cnt;
    }
    if (plen > max_out_nodes || total_atoms > max_out_atoms) {
        return -1;
    }

    int32_t *rev = (int32_t *)malloc((size_t)plen * sizeof(int32_t));
    if (!rev) return -1;
    int32_t idx_p = plen - 1;
    for (int32_t cur = goal_id; cur >= 0; cur = ctx->nodes[cur].parent) {
        rev[idx_p--] = cur;
    }

    int32_t out_a = 0;
    for (int32_t i = 0; i < plen; ++i) {
        const NodeRec *nr = &ctx->nodes[rev[i]];
        out_nodes[i * 6 + 0] = nr->x;
        out_nodes[i * 6 + 1] = nr->y;
        out_nodes[i * 6 + 2] = nr->z;
        out_nodes[i * 6 + 3] = nr->mode;
        out_nodes[i * 6 + 4] = nr->power;
        out_nodes[i * 6 + 5] = nr->seg;
        out_atom_counts[i] = nr->atom_cnt;
        const AtomRec *aa = ctx->atoms + nr->atom_off;
        for (int j = 0; j < nr->atom_cnt; ++j) {
            out_atoms[out_a * 3 + 0] = aa[j].v;
            out_atoms[out_a * 3 + 1] = aa[j].btype;
            out_atoms[out_a * 3 + 2] = aa[j].flags;
            out_a++;
        }
    }

    free(rev);
    return plen;
}
