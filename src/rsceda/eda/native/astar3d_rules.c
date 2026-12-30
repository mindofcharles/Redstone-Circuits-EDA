/*
 * Voxel soft-congestion cost, multi-branch own-net conflict checks, and
 * O(1) generation-stamped single-path self-conflict rules for the C17 A* router.
 */

#include "astar3d_internal.h"

static inline uint32_t count_non_glass(const uint8_t *rc) {
    return (uint32_t)rc[RC_DUST] + rc[RC_REP_N] + rc[RC_REP_E] + rc[RC_REP_S] +
           rc[RC_REP_W] + rc[RC_SOLID_TAG] + rc[RC_TORCH];
}

float eda_voxel_soft_penalty(
    int32_t x, int32_t y, int32_t z, int32_t v,
    uint8_t btype,
    int32_t W, int32_t H, int32_t D,
    const uint8_t *hard_ok,
    const uint8_t *r_cnt,
    const float *history,
    const float *fb_pen,
    float pres_weight
) {
    if (!(hard_ok[v] & (uint8_t)(1u << btype))) {
        return -1.0f;
    }

    /* A negative present weight requires isolation from committed nets. */
    const int strict = pres_weight < 0.0f;
    float pen = strict ? 0.0f : fb_pen[v];
    const uint8_t *rv = r_cnt + (size_t)v * RC_STRIDE;
    if (rv[RC_OCC] > 0) {
        pen += pres_weight * (1.5f + history[v]) * (float)rv[RC_OCC];
    }

    if (btype == BT_GLASS) {
        return strict && pen == 0.0f ? fb_pen[v] : pen;
    }

    if (btype == BT_DUST) {
        if (y > 0) {
            int32_t vb = v - D;
            uint32_t cnt = count_non_glass(r_cnt + (size_t)vb * RC_STRIDE);
            if (cnt) pen += pres_weight * (1.2f + history[vb]) * (float)cnt;
        }
        if (y + 1 < H) {
            int32_t va = v + D;
            const uint8_t *ra = r_cnt + (size_t)va * RC_STRIDE;
            uint32_t cnt = (uint32_t)ra[RC_TORCH] + ra[RC_SOLID_TAG];
            if (cnt) pen += pres_weight * (1.2f + history[va]) * (float)cnt;
        }
        for (int d = 0; d < 4; ++d) {
            int32_t nx = x + EDA_DX[d];
            int32_t nz = z + EDA_DZ[d];
            if ((uint32_t)nx >= (uint32_t)W || (uint32_t)nz >= (uint32_t)D) continue;
            int32_t vn = eda_vidx(nx, y, nz, H, D);
            const uint8_t *rn = r_cnt + (size_t)vn * RC_STRIDE;
            uint32_t cnt = (uint32_t)rn[RC_DUST] + rn[RC_TORCH] + rn[RC_SOLID_TAG] +
                           rn[RC_REP_N + d] + rn[RC_REP_N + EDA_OPP[d]];
            if (cnt) pen += pres_weight * (1.2f + history[vn]) * (float)cnt;

            if (y > 0) {
                int32_t vdn = vn - D;
                uint32_t dcnt = r_cnt[(size_t)vdn * RC_STRIDE + RC_DUST];
                if (dcnt) pen += pres_weight * (1.2f + history[vdn]) * (float)dcnt;
            }
            if (y + 1 < H) {
                int32_t vup = vn + D;
                uint32_t ucnt = r_cnt[(size_t)vup * RC_STRIDE + RC_DUST];
                if (ucnt) pen += pres_weight * (1.2f + history[vup]) * (float)ucnt;
            }
        }
        return strict && pen == 0.0f ? fb_pen[v] : pen;
    }

    if (btype >= BT_REP_N && btype <= BT_REP_W) {
        int d = btype - BT_REP_N;
        int32_t fx = x + EDA_DX[d], fz = z + EDA_DZ[d];
        if ((uint32_t)fx < (uint32_t)W && (uint32_t)fz < (uint32_t)D) {
            int32_t vf = eda_vidx(fx, y, fz, H, D);
            uint32_t cnt = count_non_glass(r_cnt + (size_t)vf * RC_STRIDE);
            if (cnt) pen += pres_weight * (1.2f + history[vf]) * (float)cnt;
        }
        int32_t rx = x - EDA_DX[d], rz = z - EDA_DZ[d];
        if ((uint32_t)rx < (uint32_t)W && (uint32_t)rz < (uint32_t)D) {
            int32_t vr = eda_vidx(rx, y, rz, H, D);
            uint32_t cnt = count_non_glass(r_cnt + (size_t)vr * RC_STRIDE);
            if (cnt) pen += pres_weight * (1.2f + history[vr]) * (float)cnt;
        }
        int sdirs[2] = {EDA_CW[d], EDA_CCW[d]};
        for (int i = 0; i < 2; ++i) {
            int sd = sdirs[i];
            int32_t sx = x + EDA_DX[sd], sz = z + EDA_DZ[sd];
            if ((uint32_t)sx < (uint32_t)W && (uint32_t)sz < (uint32_t)D) {
                int32_t vs = eda_vidx(sx, y, sz, H, D);
                uint32_t cnt = r_cnt[(size_t)vs * RC_STRIDE + RC_REP_N + EDA_OPP[sd]];
                if (cnt) pen += pres_weight * (1.2f + history[vs]) * (float)cnt;
            }
        }
        return strict && pen == 0.0f ? fb_pen[v] : pen;
    }

    if (btype == BT_SOLID) {
        if (rv[RC_NO_SOLID_CUT] > 0) {
            pen += pres_weight * (2.0f + history[v]) * (float)rv[RC_NO_SOLID_CUT];
        }
        if (y > 0) {
            int32_t vb = v - D;
            const uint8_t *rb = r_cnt + (size_t)vb * RC_STRIDE;
            uint32_t cnt = (uint32_t)rb[RC_DUST] + rb[RC_TORCH] +
                           rb[RC_REP_N] + rb[RC_REP_E] + rb[RC_REP_S] + rb[RC_REP_W];
            if (cnt) pen += pres_weight * (1.2f + history[vb]) * (float)cnt;
        }
        if (y + 1 < H) {
            int32_t va = v + D;
            const uint8_t *ra = r_cnt + (size_t)va * RC_STRIDE;
            uint32_t cnt = (uint32_t)ra[RC_DUST] + ra[RC_TORCH] +
                           ra[RC_REP_N] + ra[RC_REP_E] + ra[RC_REP_S] + ra[RC_REP_W];
            if (cnt) pen += pres_weight * (1.2f + history[va]) * (float)cnt;
        }
        for (int d = 0; d < 4; ++d) {
            int32_t nx = x + EDA_DX[d], nz = z + EDA_DZ[d];
            if ((uint32_t)nx >= (uint32_t)W || (uint32_t)nz >= (uint32_t)D) continue;
            int32_t vn = eda_vidx(nx, y, nz, H, D);
            const uint8_t *rn = r_cnt + (size_t)vn * RC_STRIDE;
            uint32_t cnt = (uint32_t)rn[RC_DUST] + rn[RC_TORCH] +
                           rn[RC_REP_N + d] + rn[RC_REP_N + EDA_OPP[d]];
            if (cnt) pen += pres_weight * (1.2f + history[vn]) * (float)cnt;
        }
        return strict && pen == 0.0f ? fb_pen[v] : pen;
    }

    if (btype == BT_TORCH) {
        if (y + 1 < H) {
            int32_t va = v + D;
            uint32_t cnt = count_non_glass(r_cnt + (size_t)va * RC_STRIDE);
            if (cnt) pen += pres_weight * (1.2f + history[va]) * (float)cnt;
        }
        for (int d = 0; d < 4; ++d) {
            int32_t nx = x + EDA_DX[d], nz = z + EDA_DZ[d];
            if ((uint32_t)nx >= (uint32_t)W || (uint32_t)nz >= (uint32_t)D) continue;
            int32_t vn = eda_vidx(nx, y, nz, H, D);
            uint32_t cnt = count_non_glass(r_cnt + (size_t)vn * RC_STRIDE);
            if (cnt) pen += pres_weight * (1.2f + history[vn]) * (float)cnt;
        }
        return strict && pen == 0.0f ? fb_pen[v] : pen;
    }

    return strict && pen == 0.0f ? fb_pen[v] : pen;
}

int eda_own_conflict(
    int32_t x, int32_t y, int32_t z, int32_t v,
    uint8_t btype, int16_t cur_seg, int32_t prev_v,
    int32_t W, int32_t H, int32_t D,
    const uint8_t *own_block,
    const int16_t *own_seg,
    const uint8_t *own_no_solid,
    const uint8_t *other_sink_rep
) {
    uint8_t os = other_sink_rep[v];
    if (os != 0xFF) {
        if (os == 0xFE) {
            if (btype != BT_GLASS) return 1;
        } else if (os == 0) {
            if (btype != BT_SOLID) return 1;
        } else {
            if (btype == BT_GLASS || btype == BT_TORCH) return 1;
            if (btype >= BT_REP_N && btype <= BT_REP_W && (uint8_t)(btype - 1) != os) return 1;
        }
    }
    uint8_t ex = own_block[v];
    if (ex != 0xFF) {
        if (!(ex == BT_GLASS && btype == BT_SOLID) && ex != btype) {
            return 1;
        }
    }
    if (btype == BT_DUST) {
        if (y > 0) {
            int32_t vb = v - D;
            if (vb != prev_v && own_seg[vb] >= 0 && own_seg[vb] != cur_seg) {
                uint8_t ob = own_block[vb];
                if (ob == BT_SOLID || ob == BT_TORCH) return 1;
            }
        }
        if (y + 1 < H) {
            int32_t va = v + D;
            if (va != prev_v && own_seg[va] >= 0 && own_seg[va] != cur_seg) {
                uint8_t ob = own_block[va];
                if (ob == BT_SOLID || ob == BT_TORCH) return 1;
            }
        }
        for (int d = 0; d < 4; ++d) {
            int32_t nx = x + EDA_DX[d], nz = z + EDA_DZ[d];
            if ((uint32_t)nx >= (uint32_t)W || (uint32_t)nz >= (uint32_t)D) continue;
            int32_t vn = eda_vidx(nx, y, nz, H, D);
            if (vn != prev_v && own_seg[vn] >= 0 && own_seg[vn] != cur_seg) {
                uint8_t ob = own_block[vn];
                if (ob == BT_DUST || ob == BT_SOLID || ob == BT_TORCH ||
                    ob == (uint8_t)(BT_REP_N + d) || ob == (uint8_t)(BT_REP_N + EDA_OPP[d])) {
                    return 1;
                }
            }
            if (y > 0) {
                int32_t vdn = vn - D;
                if (vdn != prev_v && own_block[vdn] == BT_DUST && own_seg[vdn] >= 0 && own_seg[vdn] != cur_seg) {
                    return 1;
                }
            }
            if (y + 1 < H) {
                int32_t vup = vn + D;
                if (vup != prev_v && own_block[vup] == BT_DUST && own_seg[vup] >= 0 && own_seg[vup] != cur_seg) {
                    return 1;
                }
            }
        }
    } else if (btype >= BT_REP_N && btype <= BT_REP_W) {
        uint8_t req_m = other_sink_rep[v];
        if (req_m != 0xFF && req_m != (uint8_t)(btype - 1)) {
            return 1;
        }
        int d = btype - BT_REP_N;
        int32_t fx = x + EDA_DX[d], fz = z + EDA_DZ[d];
        if ((uint32_t)fx < (uint32_t)W && (uint32_t)fz < (uint32_t)D) {
            int32_t vf = eda_vidx(fx, y, fz, H, D);
            if (own_seg[vf] >= 0) {
                return 1;
            }
        }
    } else if (btype == BT_SOLID) {
        if (own_no_solid[v]) {
            return 1;
        }
        if (y > 0) {
            int32_t vb = v - D;
            if (vb != prev_v && own_seg[vb] >= 0) {
                uint8_t ob = own_block[vb];
                if (ob == BT_DUST) return 1;
                if (own_seg[vb] != cur_seg && ob == BT_TORCH) return 1;
            }
        }
        if (y + 1 < H) {
            int32_t va = v + D;
            if (va != prev_v && own_seg[va] >= 0 && own_seg[va] != cur_seg) {
                uint8_t ob = own_block[va];
                if (ob == BT_DUST || ob == BT_TORCH || (ob >= BT_REP_N && ob <= BT_REP_W)) return 1;
            }
        }
        for (int d = 0; d < 4; ++d) {
            int32_t nx = x + EDA_DX[d], nz = z + EDA_DZ[d];
            if ((uint32_t)nx >= (uint32_t)W || (uint32_t)nz >= (uint32_t)D) continue;
            int32_t vn = eda_vidx(nx, y, nz, H, D);
            if (vn != prev_v && own_seg[vn] >= 0 && own_seg[vn] != cur_seg) {
                uint8_t ob = own_block[vn];
                if (ob == BT_DUST || ob == BT_TORCH ||
                    ob == (uint8_t)(BT_REP_N + d) || ob == (uint8_t)(BT_REP_N + EDA_OPP[d])) {
                    return 1;
                }
            }
        }
    } else if (btype == BT_TORCH) {
        if (y + 1 < H) {
            int32_t va = v + D;
            if (va != prev_v && own_seg[va] >= 0) return 1;
        }
        for (int d = 0; d < 4; ++d) {
            int32_t nx = x + EDA_DX[d], nz = z + EDA_DZ[d];
            if ((uint32_t)nx >= (uint32_t)W || (uint32_t)nz >= (uint32_t)D) continue;
            int32_t vn = eda_vidx(nx, y, nz, H, D);
            if (vn != prev_v && own_seg[vn] >= 0) return 1;
        }
    }
    return 0;
}

/* Strict O(1) self-conflict check using the generation-stamped ancestor grid. */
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
) {
    const uint32_t g = ctx->cur_anc_gen;
    const uint32_t *agen = ctx->anc_gen;
    const uint8_t *abt = ctx->anc_btype;
    const uint16_t *astep = ctx->anc_step;

    if (clear_ceiling_v >= 0) {
        if (fixed_solid[clear_ceiling_v] ||
            r_cnt[(size_t)clear_ceiling_v * RC_STRIDE + RC_SOLID_TAG] > 0 ||
            own_block[clear_ceiling_v] == BT_SOLID ||
            (agen[clear_ceiling_v] == g && abt[clear_ceiling_v] == BT_SOLID)) {
            return 1;
        }
        for (int i = 0; i < new_cnt; ++i) {
            if (new_atoms[i].v == clear_ceiling_v && new_atoms[i].btype == BT_SOLID) {
                return 1;
            }
        }
    }

    for (int i = 0; i < new_cnt; ++i) {
        int32_t nv = new_atoms[i].v;
        uint8_t nb = new_atoms[i].btype;
        int32_t nx = new_atoms[i].x;
        int32_t ny = new_atoms[i].y;
        int32_t nz = new_atoms[i].z;

        /* 1. Direct voxel overwrite check against stamped ancestors. */
        if (agen[nv] == g) {
            uint8_t ob = abt[nv];
            if (ob != nb) {
                if (!(nv == cur_down_v && ob == BT_GLASS && nb == BT_SOLID && astep[nv] == 0)) {
                    return 1;
                }
            }
        }

        if (nb == BT_GLASS) {
            continue;
        }

        /* 2. Never place SOLID directly above an earlier DUST on this path. */
        if (nb == BT_SOLID && ny > 0) {
            int32_t vb = nv - D;
            if (agen[vb] == g && abt[vb] == BT_DUST) {
                return 1;
            }
        }

        /* 3. Never let a downstream SOLID/TORCH touch an earlier active block (step_back >= 1). */
        if (nb == BT_SOLID || nb == BT_TORCH) {
            if (ny > 0) {
                int32_t vb = nv - D;
                if (agen[vb] == g && abt[vb] != BT_GLASS && astep[vb] >= 1) return 1;
            }
            if (ny + 1 < H) {
                int32_t va = nv + D;
                if (agen[va] == g && abt[va] != BT_GLASS && astep[va] >= 1) return 1;
            }
            for (int d = 0; d < 4; ++d) {
                int32_t qx = nx + EDA_DX[d], qz = nz + EDA_DZ[d];
                if ((uint32_t)qx >= (uint32_t)W || (uint32_t)qz >= (uint32_t)D) continue;
                int32_t qv = eda_vidx(qx, ny, qz, H, D);
                if (agen[qv] == g && abt[qv] != BT_GLASS && astep[qv] >= 1) return 1;
            }
        }

        /* 4. Never let a downstream REPEATER point into an earlier active block. */
        if (nb >= BT_REP_N && nb <= BT_REP_W) {
            int rd = nb - BT_REP_N;
            int32_t fx = nx + EDA_DX[rd], fz = nz + EDA_DZ[rd];
            if ((uint32_t)fx < (uint32_t)W && (uint32_t)fz < (uint32_t)D) {
                int32_t vf = eda_vidx(fx, ny, fz, H, D);
                if (agen[vf] == g && abt[vf] != BT_GLASS) return 1;
            }
        }

        /* 5. Never let downstream DUST touch an earlier active block >= 2 steps back. */
        if (nb == BT_DUST) {
            if (ny > 0) {
                int32_t vb = nv - D;
                if (agen[vb] == g && abt[vb] != BT_GLASS && astep[vb] >= 2) return 1;
            }
            if (ny + 1 < H) {
                int32_t va = nv + D;
                if (agen[va] == g && abt[va] != BT_GLASS && astep[va] >= 2) return 1;
            }
            for (int d = 0; d < 4; ++d) {
                int32_t qx = nx + EDA_DX[d], qz = nz + EDA_DZ[d];
                if ((uint32_t)qx >= (uint32_t)W || (uint32_t)qz >= (uint32_t)D) continue;
                int32_t qv = eda_vidx(qx, ny, qz, H, D);
                if (agen[qv] == g && abt[qv] != BT_GLASS && astep[qv] >= 2) return 1;
                if (ny > 0) {
                    int32_t qdn = qv - D;
                    if (agen[qdn] == g && abt[qdn] != BT_GLASS && astep[qdn] >= 2) return 1;
                }
                if (ny + 1 < H) {
                    int32_t qup = qv + D;
                    if (agen[qup] == g && abt[qup] != BT_GLASS && astep[qup] >= 2) return 1;
                }
            }
        }
    }

    return 0;
}
