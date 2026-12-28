/*
 * Public C17 ABI entry points and 7-mode 3D Redstone A* search kernel.
 */

#include "astar3d_internal.h"

const int EDA_DX[4]  = {0, 1, 0, -1};
const int EDA_DZ[4]  = {-1, 0, 1, 0};
const int EDA_OPP[4] = {2, 3, 0, 1};
const int EDA_CW[4]  = {1, 2, 3, 0};
const int EDA_CCW[4] = {3, 0, 1, 2};

EDA_EXPORT int32_t eda_router_abi_version(void) {
    return EDA_ROUTER_ABI_VERSION;
}

EDA_EXPORT void *eda_astar_create(int32_t W, int32_t H, int32_t D) {
    if (W <= 0 || H <= 0 || D <= 0) return NULL;
    if (W > EDA_MAX_AXIS_DIM || H > EDA_MAX_AXIS_DIM || D > EDA_MAX_AXIS_DIM) return NULL;
    int64_t n64 = (int64_t)W * (int64_t)H * (int64_t)D;
    if (n64 <= 0 || n64 > (int64_t)(INT32_MAX / 21)) return NULL;

    AStarCtx *ctx = (AStarCtx *)calloc(1, sizeof(AStarCtx));
    if (!ctx) return NULL;
    ctx->W = W;
    ctx->H = H;
    ctx->D = D;
    ctx->N = (int32_t)n64;
    size_t n_sz = (size_t)ctx->N;
    size_t slots = n_sz * 21u;
    ctx->best_g = (float *)malloc(slots * sizeof(float));
    ctx->best_gen = (uint32_t *)calloc(slots, sizeof(uint32_t));
    ctx->anc_gen = (uint32_t *)calloc(n_sz, sizeof(uint32_t));
    ctx->anc_btype = (uint8_t *)malloc(n_sz * sizeof(uint8_t));
    ctx->anc_step = (uint16_t *)malloc(n_sz * sizeof(uint16_t));
    ctx->node_cap = 65536;
    ctx->atom_cap = 262144;
    ctx->heap_cap = 65536;
    ctx->nodes = (NodeRec *)malloc((size_t)ctx->node_cap * sizeof(NodeRec));
    ctx->atoms = (AtomRec *)malloc((size_t)ctx->atom_cap * sizeof(AtomRec));
    ctx->heap = (HeapItem *)malloc((size_t)ctx->heap_cap * sizeof(HeapItem));
    ctx->gen = 1;
    ctx->cur_anc_gen = 1;
    if (!ctx->best_g || !ctx->best_gen || !ctx->anc_gen || !ctx->anc_btype ||
        !ctx->anc_step || !ctx->nodes || !ctx->atoms || !ctx->heap) {
        free(ctx->best_g);
        free(ctx->best_gen);
        free(ctx->anc_gen);
        free(ctx->anc_btype);
        free(ctx->anc_step);
        free(ctx->nodes);
        free(ctx->atoms);
        free(ctx->heap);
        free(ctx);
        return NULL;
    }
    return ctx;
}

EDA_EXPORT void eda_astar_destroy(void *handle) {
    AStarCtx *ctx = (AStarCtx *)handle;
    if (!ctx) return;
    free(ctx->best_g);
    free(ctx->best_gen);
    free(ctx->anc_gen);
    free(ctx->anc_btype);
    free(ctx->anc_step);
    free(ctx->nodes);
    free(ctx->atoms);
    free(ctx->heap);
    free(ctx);
}

/*
 * Route a single sink from Steiner branch roots.
 *
 * Returns:
 *   > 0 : number of output path nodes written into out_nodes (root .. goal)
 *     0 : no route found within max_expansions
 *    -1 : output buffer too small or allocation error
 */
EDA_EXPORT int32_t eda_astar_route_sink(
    void *handle,
    const uint8_t *hard_ok,
    const uint8_t *fixed_solid,
    const uint8_t *fixed_non_glass,
    const uint8_t *r_cnt,
    const float *history,
    const float *fb_pen,
    const uint8_t *own_block,
    const int16_t *own_dust_seg,
    const uint8_t *own_no_solid,
    const uint8_t *other_sink_rep,
    int32_t num_roots,
    const int32_t *roots_data, /* 6 ints per root: x, y, z, power, mode, seg */
    int32_t tx, int32_t ty, int32_t tz,
    int32_t req_mode_rep,
    int32_t req_min_pw,
    int32_t allow_solid_sink,
    float pres_weight,
    float h_weight,
    int32_t max_expansions,
    int32_t max_out_nodes,
    int32_t *out_nodes,        /* 6 ints per node: x, y, z, mode, power, seg */
    int32_t *out_atom_counts,  /* atom count per path node */
    int32_t max_out_atoms,
    int32_t *out_atoms         /* 3 ints per atom: v, btype, flags */
) {
    AStarCtx *ctx = (AStarCtx *)handle;
    if (!ctx) return -1;
    const int32_t W = ctx->W, H = ctx->H, D = ctx->D;

    ctx->gen++;
    if (ctx->gen == 0) {
        memset(ctx->best_gen, 0, (size_t)ctx->N * 21u * sizeof(uint32_t));
        ctx->gen = 1;
    }

    int32_t node_cnt = 0;
    int32_t atom_cnt = 0;
    int32_t heap_len = 0;

    for (int32_t i = 0; i < num_roots; ++i) {
        int32_t rx = roots_data[i * 6 + 0];
        int32_t ry = roots_data[i * 6 + 1];
        int32_t rz = roots_data[i * 6 + 2];
        int32_t rpw = roots_data[i * 6 + 3];
        int32_t rmd = roots_data[i * 6 + 4];
        int32_t rseg = roots_data[i * 6 + 5];
        if (!eda_in_bounds(rx, ry, rz, W, H, D)) continue;
        int32_t rv = eda_vidx(rx, ry, rz, H, D);
        if (eda_is_dominated(ctx, rv, rmd, rpw, 0.0f)) continue;
        eda_record_pareto(ctx, rv, rmd, rpw, 0.0f);
        if (!eda_ensure_node_cap(ctx, node_cnt + 1)) return -1;
        int32_t nid = node_cnt++;
        ctx->nodes[nid].parent = -1;
        ctx->nodes[nid].atom_off = 0;
        ctx->nodes[nid].atom_cnt = 0;
        ctx->nodes[nid].x = (int16_t)rx;
        ctx->nodes[nid].y = (int16_t)ry;
        ctx->nodes[nid].z = (int16_t)rz;
        ctx->nodes[nid].mode = (uint8_t)rmd;
        ctx->nodes[nid].power = (uint8_t)rpw;
        ctx->nodes[nid].seg = (int16_t)rseg;
        ctx->nodes[nid].g = 0.0f;
        float h = h_weight * ((float)abs(rx - tx) + 1.15f * (float)abs(ry - ty) + (float)abs(rz - tz));
        if (!eda_heap_push(ctx, &heap_len, h, 0.0f, nid)) return -1;
    }

    int32_t goal_id = -1;
    int32_t expansions = 0;

#define TRY_PUSH(NX, NY, NZ, NPW, NMD, NSEG, STEP_COST, ATOMS_ARR, ATOMS_N, CLEAR_CEIL) \
    do { \
        int32_t _nx = (NX), _ny = (NY), _nz = (NZ); \
        if (eda_in_bounds(_nx, _ny, _nz, W, H, D) && _ny >= 1) { \
            int32_t _nv = eda_vidx(_nx, _ny, _nz, H, D); \
            float _base_g = cur_g + (STEP_COST); \
            if (!eda_is_dominated(ctx, _nv, (NMD), (NPW), _base_g)) { \
                if (!eda_path_self_conflict_o1(ctx, cur_down_v, (ATOMS_ARR), (ATOMS_N), (CLEAR_CEIL), W, H, D, fixed_solid, r_cnt, own_block)) { \
                    float _pen = 0.0f; \
                    int _ok = 1; \
                    for (int _ai = 0; _ai < (ATOMS_N); ++_ai) { \
                        int32_t _av = (ATOMS_ARR)[_ai].v; \
                        uint8_t _ab = (ATOMS_ARR)[_ai].btype; \
                        int32_t _ax = (ATOMS_ARR)[_ai].x; \
                        int32_t _ay = (ATOMS_ARR)[_ai].y; \
                        int32_t _az = (ATOMS_ARR)[_ai].z; \
                        if (eda_own_conflict(_ax, _ay, _az, _av, _ab, (int16_t)(NSEG), cur_v, W, H, D, own_block, own_dust_seg, own_no_solid, other_sink_rep)) { \
                            _ok = 0; break; \
                        } \
                        float _sp = eda_voxel_soft_penalty(_ax, _ay, _az, _av, _ab, W, H, D, hard_ok, r_cnt, history, fb_pen, pres_weight); \
                        if (_sp < 0.0f) { _ok = 0; break; } \
                        _pen += _sp; \
                    } \
                    if (_ok) { \
                        float _ng = _base_g + _pen; \
                        if (!eda_is_dominated(ctx, _nv, (NMD), (NPW), _ng)) { \
                            eda_record_pareto(ctx, _nv, (NMD), (NPW), _ng); \
                            if (!eda_ensure_node_cap(ctx, node_cnt + 1) || !eda_ensure_atom_cap(ctx, atom_cnt + (ATOMS_N))) return -1; \
                            int32_t _nid = node_cnt++; \
                            int32_t _aoff = atom_cnt; \
                            for (int _ai = 0; _ai < (ATOMS_N); ++_ai) { \
                                ctx->atoms[atom_cnt++] = (ATOMS_ARR)[_ai]; \
                            } \
                            ctx->nodes[_nid].parent = cur_id; \
                            ctx->nodes[_nid].atom_off = _aoff; \
                            ctx->nodes[_nid].atom_cnt = (uint8_t)(ATOMS_N); \
                            ctx->nodes[_nid].x = (int16_t)_nx; \
                            ctx->nodes[_nid].y = (int16_t)_ny; \
                            ctx->nodes[_nid].z = (int16_t)_nz; \
                            ctx->nodes[_nid].mode = (uint8_t)(NMD); \
                            ctx->nodes[_nid].power = (uint8_t)(NPW); \
                            ctx->nodes[_nid].seg = (int16_t)(NSEG); \
                            ctx->nodes[_nid].g = _ng; \
                            float _h = h_weight * ((float)abs(_nx - tx) + 1.15f * (float)abs(_ny - ty) + (float)abs(_nz - tz)); \
                            if (!eda_heap_push(ctx, &heap_len, _ng + _h, _ng, _nid)) return -1; \
                        } \
                    } \
                } \
            } \
        } \
    } while (0)

    while (heap_len > 0 && expansions < max_expansions) {
        HeapItem item = eda_heap_pop(ctx, &heap_len);
        int32_t cur_id = item.node_id;
        int32_t x = ctx->nodes[cur_id].x;
        int32_t y = ctx->nodes[cur_id].y;
        int32_t z = ctx->nodes[cur_id].z;
        int md = ctx->nodes[cur_id].mode;
        int pw = ctx->nodes[cur_id].power;
        int16_t seg = ctx->nodes[cur_id].seg;
        float cur_g = item.g;
        int32_t cur_v = eda_vidx(x, y, z, H, D);
        int32_t cur_down_v = cur_v - D;

        if (eda_is_strictly_dominated(ctx, cur_v, md, pw, cur_g)) {
            continue;
        }

        if (x == tx && y == ty && z == tz) {
            if (req_mode_rep == 0) {
                if (md == MODE_SOLID && pw == 15) {
                    goal_id = cur_id;
                    break;
                }
            } else if ((md == MODE_DUST && pw >= req_min_pw) ||
                md == req_mode_rep ||
                (allow_solid_sink == 1 && (md == MODE_SOLID || md == MODE_WEAK_SOLID)) ||
                (allow_solid_sink == 2 && md == MODE_SOLID && pw == 15)) {
                goal_id = cur_id;
                break;
            }
        }

        expansions++;
        eda_stamp_ancestor_path(ctx, cur_id);
        AtomRec a[5];

        if (md == MODE_DUST) {
            int can_climb = 0;
            int32_t cur_above_v = -1;
            if (y + 1 < H) {
                cur_above_v = cur_v + D;
                if (!fixed_non_glass[cur_above_v] &&
                    (own_block[cur_above_v] == 0xFF || own_block[cur_above_v] == BT_GLASS)) {
                    can_climb = 1;
                }
            }

            for (int d = 0; d < 4; ++d) {
                int32_t nx = x + EDA_DX[d];
                int32_t nz = z + EDA_DZ[d];
                if ((uint32_t)nx >= (uint32_t)W || (uint32_t)nz >= (uint32_t)D) continue;
                int32_t nv = eda_vidx(nx, y, nz, H, D);

                if (pw >= 2) {
                    a[0] = eda_make_atom(nv - D, nx, y - 1, nz, BT_GLASS, 0);
                    a[1] = eda_make_atom(nv, nx, y, nz, BT_DUST, ATOM_TAGGED);
                    TRY_PUSH(nx, y, nz, pw - 1, MODE_DUST, seg, 1.0f, a, 2, -1);
                }

                if (pw >= 1) {
                    if (fixed_solid[nv - D]) {
                        a[0] = eda_make_atom(nv, nx, y, nz, (uint8_t)(BT_REP_N + d), ATOM_TAGGED);
                        TRY_PUSH(nx, y, nz, 15, MODE_REP_N + d, seg + 1, 1.35f, a, 1, -1);
                    } else {
                        a[0] = eda_make_atom(nv - D, nx, y - 1, nz, BT_GLASS, 0);
                        a[1] = eda_make_atom(nv, nx, y, nz, (uint8_t)(BT_REP_N + d), ATOM_TAGGED);
                        TRY_PUSH(nx, y, nz, 15, MODE_REP_N + d, seg + 1, 1.35f, a, 2, -1);
                    }
                }

                if (pw >= 2 && can_climb) {
                    a[0] = eda_make_atom(nv, nx, y, nz, BT_GLASS, 0);
                    a[1] = eda_make_atom(nv + D, nx, y + 1, nz, BT_DUST, ATOM_TAGGED | ATOM_DIAG);
                    TRY_PUSH(nx, y + 1, nz, pw - 1, MODE_DUST, seg, 1.25f, a, 2, cur_above_v);
                }

                if (pw >= 2 && y >= 2) {
                    if (!fixed_non_glass[nv] &&
                        (own_block[nv] == 0xFF || own_block[nv] == BT_GLASS)) {
                        a[0] = eda_make_atom(cur_down_v, x, y - 1, z, BT_SOLID, ATOM_TAGGED);
                        a[1] = eda_make_atom(nv - 2 * D, nx, y - 2, nz, BT_GLASS, 0);
                        a[2] = eda_make_atom(nv - D, nx, y - 1, nz, BT_DUST, ATOM_TAGGED | ATOM_DIAG);
                        TRY_PUSH(nx, y - 1, nz, pw - 1, MODE_DUST, seg, 1.35f, a, 3, nv);
                    }
                }

                if (pw >= 1 && y >= 2) {
                    if (fixed_solid[nv - 2 * D]) {
                        a[0] = eda_make_atom(cur_down_v, x, y - 1, z, BT_SOLID, ATOM_TAGGED);
                        a[1] = eda_make_atom(nv - D, nx, y - 1, nz, (uint8_t)(BT_REP_N + d), ATOM_TAGGED);
                        TRY_PUSH(nx, y - 1, nz, 15, MODE_REP_N + d, seg + 1, 1.55f, a, 2, -1);
                    } else {
                        a[0] = eda_make_atom(cur_down_v, x, y - 1, z, BT_SOLID, ATOM_TAGGED);
                        a[1] = eda_make_atom(nv - 2 * D, nx, y - 2, nz, BT_GLASS, 0);
                        a[2] = eda_make_atom(nv - D, nx, y - 1, nz, (uint8_t)(BT_REP_N + d), ATOM_TAGGED);
                        TRY_PUSH(nx, y - 1, nz, 15, MODE_REP_N + d, seg + 1, 1.55f, a, 3, -1);
                    }
                }
            }

            if (allow_solid_sink == 1 && req_mode_rep != 0 && pw >= 1 && x == tx && y == ty + 1 && z == tz) {
                a[0] = eda_make_atom(cur_down_v, tx, ty, tz, BT_SOLID, ATOM_TAGGED);
                TRY_PUSH(tx, ty, tz, 1, MODE_WEAK_SOLID, seg, 0.5f, a, 1, -1);
            }
        } else if (md >= MODE_REP_N && md <= MODE_REP_W) {
            int d = md - MODE_REP_N;
            int32_t fx = x + EDA_DX[d];
            int32_t fz = z + EDA_DZ[d];
            if ((uint32_t)fx < (uint32_t)W && (uint32_t)fz < (uint32_t)D) {
                int32_t fv = eda_vidx(fx, y, fz, H, D);

                a[0] = eda_make_atom(fv - D, fx, y - 1, fz, BT_GLASS, 0);
                a[1] = eda_make_atom(fv, fx, y, fz, BT_DUST, ATOM_TAGGED);
                TRY_PUSH(fx, y, fz, 15, MODE_DUST, seg, 1.0f, a, 2, -1);

                if (fixed_solid[fv - D]) {
                    a[0] = eda_make_atom(fv, fx, y, fz, (uint8_t)(BT_REP_N + d), ATOM_TAGGED);
                    TRY_PUSH(fx, y, fz, 15, md, seg + 1, 1.35f, a, 1, -1);
                } else {
                    a[0] = eda_make_atom(fv - D, fx, y - 1, fz, BT_GLASS, 0);
                    a[1] = eda_make_atom(fv, fx, y, fz, (uint8_t)(BT_REP_N + d), ATOM_TAGGED);
                    TRY_PUSH(fx, y, fz, 15, md, seg + 1, 1.35f, a, 2, -1);
                }

                a[0] = eda_make_atom(fv, fx, y, fz, BT_SOLID, ATOM_TAGGED);
                TRY_PUSH(fx, y, fz, 15, MODE_SOLID, seg, 1.3f, a, 1, -1);

                if (y + 4 < H) {
                    a[0] = eda_make_atom(fv, fx, y, fz, BT_SOLID, ATOM_TAGGED);
                    a[1] = eda_make_atom(fv + D, fx, y + 1, fz, BT_TORCH, ATOM_TAGGED);
                    a[2] = eda_make_atom(fv + 2 * D, fx, y + 2, fz, BT_SOLID, ATOM_TAGGED);
                    a[3] = eda_make_atom(fv + 3 * D, fx, y + 3, fz, BT_TORCH, ATOM_TAGGED);
                    a[4] = eda_make_atom(fv + 4 * D, fx, y + 4, fz, BT_SOLID, ATOM_TAGGED);
                    TRY_PUSH(fx, y + 4, fz, 15, MODE_SOLID, seg + 2, 5.2f, a, 5, -1);
                }
            }
        } else if (md == MODE_SOLID) {
            for (int d = 0; d < 4; ++d) {
                int32_t nx = x + EDA_DX[d];
                int32_t nz = z + EDA_DZ[d];
                if ((uint32_t)nx >= (uint32_t)W || (uint32_t)nz >= (uint32_t)D) continue;
                int32_t nv = eda_vidx(nx, y, nz, H, D);

                a[0] = eda_make_atom(nv - D, nx, y - 1, nz, BT_GLASS, 0);
                a[1] = eda_make_atom(nv, nx, y, nz, BT_DUST, ATOM_TAGGED);
                TRY_PUSH(nx, y, nz, 15, MODE_DUST, seg, 1.0f, a, 2, -1);

                if (fixed_solid[nv - D]) {
                    a[0] = eda_make_atom(nv, nx, y, nz, (uint8_t)(BT_REP_N + d), ATOM_TAGGED);
                    TRY_PUSH(nx, y, nz, 15, MODE_REP_N + d, seg + 1, 1.35f, a, 1, -1);
                } else {
                    a[0] = eda_make_atom(nv - D, nx, y - 1, nz, BT_GLASS, 0);
                    a[1] = eda_make_atom(nv, nx, y, nz, (uint8_t)(BT_REP_N + d), ATOM_TAGGED);
                    TRY_PUSH(nx, y, nz, 15, MODE_REP_N + d, seg + 1, 1.35f, a, 2, -1);
                }
            }

            if (y + 1 < H) {
                a[0] = eda_make_atom(cur_v + D, x, y + 1, z, BT_DUST, ATOM_TAGGED);
                TRY_PUSH(x, y + 1, z, 15, MODE_DUST, seg, 1.05f, a, 1, -1);
            }

            if (y >= 2) {
                a[0] = eda_make_atom(cur_v - 2 * D, x, y - 2, z, BT_GLASS, 0);
                a[1] = eda_make_atom(cur_v - D, x, y - 1, z, BT_DUST, ATOM_TAGGED);
                TRY_PUSH(x, y - 1, z, 15, MODE_DUST, seg, 1.15f, a, 2, -1);
            }

            if (y + 4 < H) {
                a[0] = eda_make_atom(cur_v + D, x, y + 1, z, BT_TORCH, ATOM_TAGGED);
                a[1] = eda_make_atom(cur_v + 2 * D, x, y + 2, z, BT_SOLID, ATOM_TAGGED);
                a[2] = eda_make_atom(cur_v + 3 * D, x, y + 3, z, BT_TORCH, ATOM_TAGGED);
                a[3] = eda_make_atom(cur_v + 4 * D, x, y + 4, z, BT_SOLID, ATOM_TAGGED);
                TRY_PUSH(x, y + 4, z, 15, MODE_SOLID, seg + 2, 4.8f, a, 4, -1);
            }
        } else if (md == MODE_WEAK_SOLID) {
            for (int d = 0; d < 4; ++d) {
                int32_t nx = x + EDA_DX[d];
                int32_t nz = z + EDA_DZ[d];
                if ((uint32_t)nx >= (uint32_t)W || (uint32_t)nz >= (uint32_t)D) continue;
                int32_t nv = eda_vidx(nx, y, nz, H, D);
                if (fixed_solid[nv - D]) {
                    a[0] = eda_make_atom(nv, nx, y, nz, (uint8_t)(BT_REP_N + d), ATOM_TAGGED);
                    TRY_PUSH(nx, y, nz, 15, MODE_REP_N + d, seg + 1, 1.35f, a, 1, -1);
                } else {
                    a[0] = eda_make_atom(nv - D, nx, y - 1, nz, BT_GLASS, 0);
                    a[1] = eda_make_atom(nv, nx, y, nz, (uint8_t)(BT_REP_N + d), ATOM_TAGGED);
                    TRY_PUSH(nx, y, nz, 15, MODE_REP_N + d, seg + 1, 1.35f, a, 2, -1);
                }
            }
        }
    }

#undef TRY_PUSH

    if (goal_id < 0) {
        return 0;
    }
    return eda_write_result_path(
        ctx, goal_id, max_out_nodes, out_nodes, out_atom_counts, max_out_atoms, out_atoms
    );
}
